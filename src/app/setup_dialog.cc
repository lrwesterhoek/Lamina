// The Settings window and the steps of the first start (setup_dialog.h); the programs' status is read in a thread (each
// binary's --version and the Python's imports can take seconds: the dialog never freezes on them).
#include "setup_dialog.h"

#include <signal.h>
#include "../posix_compat.h"

#include <filesystem>
#include <thread>

#include <QApplication>
#include <QCheckBox>
#include <QDir>
#include <QFileDialog>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QPointer>
#include <QProcess>
#include <QPushButton>
#include <QStackedWidget>
#include <QTabWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
#include "../analysis/proc.h"
#include "../analysis/run_layout.h"
#include "../analysis/util.h"
#include "../env_knobs.h"
#include "run_panel.h"
#include "widgets.h"

namespace lamina::app {

namespace {

constexpr const char* kTngRegister = "https://www.tng-project.org/users/register/";

QLabel* title(const QString& text) { return new QLabel("<h3>" + text + "</h3>"); }

QLabel* text_label(const QString& text) {
    auto* lab = new QLabel(text);
    lab->setWordWrap(true);
    lab->setTextInteractionFlags(Qt::TextSelectableByMouse);
    return lab;
}

std::string expanded(const std::string& p) { return runlog::expand_user(p); }

bool is_dir(const std::string& p) {
    std::error_code ec;
    return !p.empty() && std::filesystem::is_directory(p, ec);
}

bool on_icloud(const std::string& p) { return canonical_path(p).find("Mobile Documents") != std::string::npos; }

std::string typed(const QLineEdit* e) { return ss(e->text().trimmed()); }

// the data folder there is, else the one of the home folder
std::string proposed_root(const std::string& data_root) {
    if (is_dir(expanded(data_root))) return data_root;
    const std::string mine = lamina::runs::home_folder(), old = expanded("~/DTFE-data");
    return !is_dir(mine) && is_dir(old) ? old : mine;
}

// the '…' beside a path
QToolButton* browse_button(const std::function<void()>& pressed) {
    auto* b = new QToolButton;
    b->setText("…");
    QObject::connect(b, &QToolButton::clicked, b, pressed);
    return b;
}

std::string joined(const std::vector<std::string>& cmd) {
    std::string s;
    for (const auto& w : cmd) s += (s.empty() ? "" : " ") + w;
    return s;
}

QString strip_right(QString s) {
    while (!s.isEmpty() && s.back().isSpace()) s.chop(1);
    return s;
}

QStringList args_of(const std::vector<std::string>& cmd) {
    QStringList a;
    for (size_t i = 1; i < cmd.size(); i++) a << qs(cmd[i]);
    return a;
}

// what the programs page lists (setup_wizard._programs), read off the GUI thread
struct Programs {
    std::string text;
    bool built = false, doubles = false, two_d = false;
};

Programs read_programs() {
    Programs p;
    std::vector<std::string> lines;
    bool both = true;
    for (const char* name : jobs::kBinaries) {
        const auto s = jobs::binary_status(name);
        lines.push_back((s.old ? "⚠ " : s.ok ? "✔ " : "✖ ") + s.text);
        both = both && s.ok;
    }
    const auto lam = jobs::lamina_status();
    lines.push_back((lam.old ? "⚠ " : lam.ok ? "✔ " : "✖ ") + lam.text);
    p.built = both && lam.ok;
    p.doubles = p.two_d = true;
    for (const char* name : jobs::kDoubleBinaries) {
        const auto s = jobs::binary_status(name);
        lines.push_back((s.old ? "⚠ " : s.ok ? "✔ " : "○ ") + s.text);
        p.doubles = p.doubles && s.ok;
    }
    for (const char* name : jobs::kTwoDBinaries) {
        const auto s = jobs::binary_status(name);
        lines.push_back((s.old ? "⚠ " : s.ok ? "✔ " : "○ ") + s.text);
        p.two_d = p.two_d && s.ok;
    }
    const auto py = jobs::python_status();
    lines.push_back((py.ok ? "✔ " : "⚠ ") + py.text);
#ifdef __APPLE__
    const std::string how = ": brew install wget";
#else
    const std::string how;
#endif
    if (lamina::which("wget").empty()) lines.push_back("⚠ wget is missing (for TNG downloads)" + how);
    for (size_t i = 0; i < lines.size(); i++) p.text += (i ? "\n" : "") + lines[i];
    return p;
}

}  // namespace

SetupDialog::SetupDialog(QWidget* parent, const std::string& data_root, bool first, const AppSettings& now)
    : QDialog(parent), first_(first), was_(now) {
    setWindowTitle(first ? "Setup" : "Settings");
    resize(720, 520);
    auto* v = new QVBoxLayout(this);
    if (!first) {
        tabs_ = new QTabWidget;
        tabs_->addTab(build_folders_page(data_root), "Folders");
        tabs_->addTab(build_programs_page(), "Programs");
        tabs_->addTab(build_key_page(), "TNG key");
        connect(tabs_, &QTabWidget::currentChanged, this, [this](int i) { show_page(i); });
        v->addWidget(tabs_, 1);
        notify_ = new QCheckBox("Notify when a job or the queue ends");
        notify_->setObjectName("notify");
        notify_->setChecked(now.notify);
        v->addWidget(notify_);
        auto* nav = new QHBoxLayout;
        demo_btn_ = new QPushButton("Run the demo");
        demo_btn_->setObjectName("demo");
        demo_btn_->setAutoDefault(false);
        demo_btn_->setToolTip("Makes a small test simulation, runs PS-DTFE and opens it in Explore");
        connect(demo_btn_, &QPushButton::clicked, this, [this] {
            run_demo = true;
            accept();
            if (isVisible() && !cache_proc_) run_demo = false;
        });
        skip_ = new QPushButton("Cancel");
        skip_->setObjectName("skip");
        skip_->setAutoDefault(false);
        connect(skip_, &QPushButton::clicked, this, [this] { reject(); });
        next_ = new QPushButton("OK");
        next_->setObjectName("next");
        next_->setDefault(true);
        connect(next_, &QPushButton::clicked, this, [this] { accept(); });
        busy_ = new QLabel("");
        busy_->setStyleSheet("color: gray");
        nav->addWidget(demo_btn_);
        nav->addStretch(1);
        nav->addWidget(busy_);
        nav->addWidget(skip_);
        nav->addWidget(next_);
        v->addLayout(nav);
        folder_notes();
        show_page(FOLDERS);
        return;
    }
    step_ = new QLabel("");
    step_->setStyleSheet("color: gray");
    v->addWidget(step_);
    pages_ = new QStackedWidget;
    v->addWidget(pages_, 1);
    auto* nav = new QHBoxLayout;
    skip_ = new QPushButton("Skip setup");
    skip_->setObjectName("skip");
    connect(skip_, &QPushButton::clicked, this, [this] { reject(); });
    back_ = new QPushButton("Back");
    connect(back_, &QPushButton::clicked, this, [this] { go(-1); });
    next_ = new QPushButton("Next");
    next_->setObjectName("next");
    next_->setDefault(true);
    connect(next_, &QPushButton::clicked, this, [this] { go(+1); });
    busy_ = new QLabel("");
    busy_->setStyleSheet("color: gray");
    nav->addWidget(skip_);
    nav->addStretch(1);
    nav->addWidget(busy_);
    nav->addWidget(back_);
    nav->addWidget(next_);
    v->addLayout(nav);

    for (QWidget* page : {build_root_page(data_root), build_programs_page(), build_key_page(), build_demo_page()})
        pages_->addWidget(page);
    root_note();
    go(0);
}

SetupDialog::~SetupDialog() {
    ++programs_gen_;
    if (cache_proc_) {
        cache_proc_->disconnect(this);
        cache_proc_->waitForFinished(-1);       // a move is waited for, never killed mid-way
    }
    kill_build();
}

// ------------------------------------------------------------------------------------------------ pages
QWidget* SetupDialog::build_root_page(const std::string& data_root) {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    pv->addWidget(title("Data folder"));
    pv->addWidget(text_label("Every simulation and its grids go here"));
    auto* row = new QHBoxLayout;
    const bool there = is_dir(expanded(data_root));
    root_ = new QLineEdit(qs(proposed_root(data_root)));
    connect(root_, &QLineEdit::textChanged, this, [this] { root_note(); });
    row->addWidget(root_, 1);
    row->addWidget(browse_button([this] {
        const QString d = QFileDialog::getExistingDirectory(this, "Data folder", root_->text());
        if (!d.isEmpty()) root_->setText(d);
    }));
    pv->addLayout(row);
    root_info_ = text_label("");
    pv->addWidget(root_info_);
    if (!data_root.empty() && !there)
        pv->addWidget(text_label(qs(data_root + " is not there. Is its disk connected?")));
    // the analysis caches out of iCloud Drive: offered only while the repository is synced AND the caches are still
    // inside it; the move is analyze.py's own, run as a process so a gigabyte of copying never freezes the dialog
    const auto offer = jobs::icloud_cache_offer();
    cache_box_ = new QWidget;
    auto* cv = new QVBoxLayout(cache_box_);
    cv->setContentsMargins(0, kSectionGap, 0, 0);
    cv->addWidget(text_label("The caches are on iCloud Drive and get uploaded. Move them to:"));
    auto* crow = new QHBoxLayout;
    cache_dir_ = new QLineEdit(qs(offer ? *offer : jobs::local_cache_dir()));
    crow->addWidget(cache_dir_, 1);
    crow->addWidget(browse_button([this] {
        const QString d = QFileDialog::getExistingDirectory(this, "Cache folder", cache_dir_->text());
        if (!d.isEmpty()) cache_dir_->setText(d);
    }));
    cache_btn_ = new QPushButton("Move");
    cache_btn_->setObjectName("move_caches");
    connect(cache_btn_, &QPushButton::clicked, this, [this] { move_cache(); });
    crow->addWidget(cache_btn_);
    cv->addLayout(crow);
    cache_info_ = text_label("");
    cv->addWidget(cache_info_);
    pv->addWidget(cache_box_);
    cache_box_->setVisible(offer.has_value());
    pv->addStretch(1);
    return p;
}

// the Folders page: each folder with its disk's free space, and under them why OK did not close the window
QWidget* SetupDialog::build_folders_page(const std::string& data_root) {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    auto* grid = new QGridLayout;
    grid->setColumnStretch(1, 1);
    const auto row = [&](const QString& name, const char* id, const std::string& value) {
        auto* edit = new QLineEdit(qs(value));
        edit->setObjectName(id);
        auto* state = new QLabel;
        state->setStyleSheet("color: gray");
        state->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        const int r = grid->rowCount();
        grid->addWidget(new QLabel(name), r, 0);
        grid->addWidget(edit, r, 1);
        grid->addWidget(browse_button([this, edit, name] {
            const QString from = edit->text().isEmpty() ? QDir::homePath() : edit->text();
            const QString d = QFileDialog::getExistingDirectory(this, name, from);
            if (!d.isEmpty()) edit->setText(d);
        }), r, 2);
        grid->addWidget(state, r, 3);
        connect(edit, &QLineEdit::textChanged, this, [this] { folder_notes(); });
        rows_.push_back({edit, state, value, name.toLower()});
        return edit;
    };
    root_ = row("Data folder", "data_folder", data_root);
    scratch_ = row("Scratch folder", "scratch_folder", was_.folders.scratch);
    scratch_->setPlaceholderText("none: grids in memory");
    scratch_->setToolTip("A local folder: large grids go to disk instead of memory");
    tess_ = row("Tessellation folder", "tessellation_folder", was_.folders.tessellation);
    tess_->setToolTip("A local folder: the tessellations kept for Explore");
    figures_ = row("Figures folder", "figures_folder", was_.folders.figures);
    figures_->setPlaceholderText(qs(jobs::figures_root()));
    cache_was_ = jobs::analysis_cache_dir();
    cache_dir_ = row("Cache folder", "cache_folder", cache_was_);
    if (::Env::value("LAMINA_ANALYSIS_CACHE") && *::Env::value("LAMINA_ANALYSIS_CACHE")) {
        for (int c : {1, 2}) grid->itemAtPosition(grid->rowCount() - 1, c)->widget()->setEnabled(false);
        cache_dir_->setToolTip("Set by LAMINA_ANALYSIS_CACHE");
    }
    if (data_root.empty()) root_->setText(qs(proposed_root("")));
    pv->addLayout(grid);
    cache_info_ = text_label("");
    pv->addWidget(cache_info_);
    pv->addStretch(1);
    return p;
}

QWidget* SetupDialog::build_programs_page() {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    if (first_) pv->addWidget(title("Programs"));
    prog_info_ = new QLabel("");
    prog_info_->setWordWrap(true);
    prog_info_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    pv->addWidget(prog_info_);
    auto* row = new QHBoxLayout;
    build_btn_ = new QPushButton("Build the programs");
    build_btn_->setObjectName("build");
    connect(build_btn_, &QPushButton::clicked, this, [this] { start_build(); });
    row->addWidget(build_btn_);
    row->addStretch(1);
    pv->addLayout(row);
    build_double_ = new QCheckBox("Also build the double-precision programs");
    pv->addWidget(build_double_);
    build_2d_ = new QCheckBox("Also build the 2D programs");
    pv->addWidget(build_2d_);
    build_log_ = new QPlainTextEdit;
    build_log_->setReadOnly(true);
    build_log_->setMaximumBlockCount(4000);
    follow_end(build_log_);
    pv->addWidget(build_log_, 1);
    // an installed app (scripts/package: no Makefile beside the programs) cannot build them: they came with it
    if (!std::filesystem::exists(jobs::places().repo + "/Makefile")) {
        for (QWidget* w : {static_cast<QWidget*>(build_btn_), static_cast<QWidget*>(build_double_),
                           static_cast<QWidget*>(build_2d_), static_cast<QWidget*>(build_log_)})
            w->setVisible(false);
        pv->addWidget(text_label("Installed with the app, and updated with it"));
        pv->addStretch(1);
    }
    if (!first_) {
        auto* mrow = new QHBoxLayout;
        monofonic_ = new QLineEdit(qs(was_.monofonic));
        monofonic_->setObjectName("monofonic");
        monofonic_->setPlaceholderText("monofonIC");
        monofonic_->setToolTip("The program that makes the initial conditions of a new simulation");
        mrow->addWidget(new QLabel("monofonIC"));
        mrow->addWidget(monofonic_, 1);
        mrow->addWidget(browse_button([this] {
            const QString f = QFileDialog::getOpenFileName(this, "The monofonIC program", monofonic_->text());
            if (!f.isEmpty()) monofonic_->setText(f);
        }));
        pv->addLayout(mrow);
    }
    return p;
}

QWidget* SetupDialog::build_key_page() {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    if (first_) pv->addWidget(title("TNG downloads (optional)"));
    QLabel* about = text_label(QString("TNG downloads need a free API key from your <a href=\"%1\">tng-project.org</a> "
                                       "account page").arg(kTngRegister));
    about->setTextInteractionFlags(Qt::TextBrowserInteraction);
    about->setOpenExternalLinks(true);
    pv->addWidget(about);
    key_state_ = text_label("");
    pv->addWidget(key_state_);
    auto* row = new QHBoxLayout;
    key_ = new QLineEdit;
    key_->setEchoMode(QLineEdit::Password);
    key_->setPlaceholderText("Paste the API key");
    row->addWidget(key_, 1);
    pv->addLayout(row);
    pv->addStretch(1);
    return p;
}

QWidget* SetupDialog::build_demo_page() {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    pv->addWidget(title("Demo"));
    pv->addWidget(text_label("Makes a small test simulation, runs PS-DTFE and opens it in Explore"));
    demo_ = new QCheckBox("Run the demo");
    demo_->setChecked(true);
    pv->addWidget(demo_);
    pv->addStretch(1);
    return p;
}

// ------------------------------------------------------------------------------------------------ navigation
void SetupDialog::go(int delta) {
    if (delta > 0 && !save_key()) return;
    const int i = pages_->currentIndex() + delta;
    if (i >= pages_->count()) {
        finish();
        return;
    }
    show_page(std::max(0, i));
}

int SetupDialog::page() const { return first_ ? pages_->currentIndex() : tabs_->currentIndex(); }

void SetupDialog::show_page(int i) {
    if (first_) {
        pages_->setCurrentIndex(i);
        step_->setText(QString("Step %1 of %2").arg(i + 1).arg(pages_->count()));
        back_->setEnabled(i > 0);
        next_->setText(i == pages_->count() - 1 ? "Finish" : "Next");
    } else if (tabs_->currentIndex() != i) {
        return tabs_->setCurrentIndex(i);        // (which shows it)
    }
    if (i == PROGRAMS) programs();
    if (i == KEY) key_state_->setText(jobs::api_key_available() ? "A key is saved" : "No key saved");
    busy();
}

void SetupDialog::focus_row(const std::string& name) {
    show_page(FOLDERS);
    if (auto* e = findChild<QLineEdit*>(qs(name))) e->setFocus(), e->selectAll();
}

// a build or a move of the caches going on: the window stays open until it has ended
void SetupDialog::busy() {
    const bool on = build_ || cache_proc_;
    skip_->setEnabled(!on);
    next_->setEnabled(!on || (first_ && pages_->currentIndex() + 1 < pages_->count()));
    if (demo_btn_) demo_btn_->setEnabled(!on);
    busy_->setText(build_ ? "Building…" : cache_proc_ ? "Moving the caches…" : "");
}

// beside each folder of the Folders page: its disk's free space, or what is wrong with it
void SetupDialog::folder_notes() {
    tess_->setPlaceholderText(typed(scratch_).empty() ? "beside the data" : "in the scratch folder");
    for (const FolderRow& r : rows_) {
        const std::string text = typed(r.edit), path = expanded(r.edit == figures_ && text.empty() ? jobs::figures_root() : text);
        std::string state;
        if (path.empty()) state = "";
        else if (!is_dir(path) && text == r.was && r.edit != cache_dir_ && !text.empty()) state = "not found";
        else state = (is_dir(path) ? "" : "new, ") + gb::disk(disk_free_bytes(nearest_folder(path))) + " free";
        if (!path.empty() && on_icloud(path)) state = "⚠ iCloud Drive";
        if (r.edit == root_) {
            if (path != sims_of_) count_sims(path);
            QStringList names;
            if (sims_ && is_dir(path)) {
                state = (sims_->empty() ? "no simulations" : std::to_string(sims_->size()) + (sims_->size() == 1 ? " simulation" : " simulations")) + " · " + state;
                for (const auto& s : *sims_) names << qs(s);
            }
            r.state->setToolTip(names.join("\n"));
        }
        r.state->setText(qs(state));
    }
}

// the simulations of a data folder, for its note: counted off this thread (a slow disk, a large folder)
void SetupDialog::count_sims(const std::string& root) {
    sims_of_ = root;
    sims_.reset();
    if (root.empty()) return;
    QPointer<SetupDialog> self(this);
    std::thread([self, root] {
        auto found = jobs::simulations(root);
        QMetaObject::invokeMethod(
            qApp,
            [self, root, found = std::move(found)] {
                if (!self || root != self->sims_of_) return;
                self->sims_ = found;
                self->folder_notes();
            },
            Qt::QueuedConnection);
    }).detach();
}

void SetupDialog::root_note() {
    const std::string root = expanded(ss(root_->text().trimmed()));
    QString info;
    if (is_dir(root)) {
        const auto sims = jobs::simulations(root);
        const double free = disk_free_bytes(root);
        std::string t = "Found " + std::to_string(sims.size()) + " simulation" + (sims.size() != 1 ? "s" : "");
        if (!sims.empty()) {
            std::string list;
            for (size_t k = 0; k < sims.size() && k < 5; k++) list += (k ? ", " : "") + sims[k];
            t += " (" + list + (sims.size() > 5 ? "…" : "") + ")";
        }
        info = qs(t + " · " + gb::disk(free) + " free");
    } else {
        info = "New folder: it will be created";
    }
    if (root.find("Mobile Documents") != std::string::npos)
        info += " · ⚠ iCloud Drive uploads every grid: use another disk";
    root_info_->setText(info);
}

// ------------------------------------------------------------------------------------------------ the caches
void SetupDialog::move_cache() {
    if (cache_proc_) return;
    const std::string folder = ss(cache_dir_->text().trimmed());
    if (folder.empty()) {
        cache_info_->setText("Choose a folder first");
        return;
    }
    const auto cmd = jobs::cache_move_command(folder);
    cache_out_.clear();
    cache_proc_ = new QProcess(this);
    cache_proc_->setWorkingDirectory(qs(jobs::places().repo + "/python"));
    cache_proc_->setProcessChannelMode(QProcess::MergedChannels);
    QProcess* proc = cache_proc_;
    auto read = [this, proc] {
        const QString text = QString::fromUtf8(proc->readAllStandardOutput());
        for (const QString& ln : text.split('\n'))
            if (!ln.trimmed().isEmpty()) cache_out_.push_back(ss(ln));
    };
    connect(proc, &QProcess::readyReadStandardOutput, this, read);
    connect(proc, &QProcess::finished, this, [this, read](int code, QProcess::ExitStatus) {
        read();
        cache_done(code);
    });
    connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || cache_proc_ != proc) return;
        cache_info_->setText(qs("Cannot start " + jobs::analysis_python() + ": ") + proc->errorString());
        cache_proc_ = nullptr;
        proc->deleteLater();
        if (cache_btn_) cache_btn_->setEnabled(true);
        run_demo = false;
        busy();
    });
    if (cache_btn_) cache_btn_->setEnabled(false);
    busy();
    cache_info_->setText("Moving the caches…");
    proc->start(qs(cmd[0]), args_of(cmd));
}

void SetupDialog::cache_done(int code) {
    if (cache_proc_) cache_proc_->deleteLater();
    cache_proc_ = nullptr;
    busy();
    const auto& lines = cache_out_;
    if (code == 0 && !first_) return QDialog::accept();
    if (code == 0) {
        // the app reads the cache folder's setting at each use (jobs::analysis_cache_dir): nothing to repoint
        std::string last = lines.empty() ? "" : lines.back();
        for (auto it = lines.rbegin(); it != lines.rend(); ++it)
            if (it->rfind("Moved", 0) == 0 || it->find("already there") != std::string::npos) {
                last = *it;
                break;
            }
        cache_info_->setText("✔ " + qs(last).trimmed());
        cache_box_->setEnabled(false);
    } else {
        QStringList why;
        for (const auto& ln : lines) {
            const QString t = qs(ln).trimmed();
            if (t.startsWith("!!")) {
                QString w = t;
                while (w.startsWith('!')) w.remove(0, 1);
                why << w.trimmed();
            }
        }
        QStringList tail;
        for (size_t k = lines.size() > 4 ? lines.size() - 4 : 0; k < lines.size(); k++) tail << qs(lines[k]);
        cache_info_->setText("Caches not moved: " + (why.isEmpty() ? tail.join("\n") : why.join(" ")));
        if (cache_btn_) cache_btn_->setEnabled(true);
        run_demo = false;
    }
}

// ------------------------------------------------------------------------------------------------ the programs
std::vector<std::vector<std::string>> SetupDialog::build_commands() const {
    std::vector<std::vector<std::string>> c = {jobs::build_command()};
    if (build_double_->isChecked()) c.push_back(jobs::build_command(true));
    if (build_2d_->isChecked()) c.push_back(jobs::build_command(false, 2));
    return c;
}

void SetupDialog::show_programs(const std::string& text, bool built, bool doubles, bool two_d) {
    prog_info_->setText(qs(text));
    if (!build_) build_btn_->setText(built ? "Rebuild the programs" : "Build the programs");
    if (doubles && !build_double_->isChecked()) build_double_->setChecked(true);   // a pair that exists is kept up to date
    if (two_d && !build_2d_->isChecked()) build_2d_->setChecked(true);
}

void SetupDialog::programs() {
    const int gen = ++programs_gen_;
    if (prog_info_->text().isEmpty()) prog_info_->setText("Checking the programs…");
    QPointer<SetupDialog> self(this);
    std::thread([self, gen] {
        Programs p = read_programs();
        QMetaObject::invokeMethod(
            qApp,
            [self, gen, p = std::move(p)] {
                if (!self || gen != self->programs_gen_) return;
                self->show_programs(p.text, p.built, p.doubles, p.two_d);
            },
            Qt::QueuedConnection);
    }).detach();
}

void SetupDialog::programs_now() {
    ++programs_gen_;
    const Programs p = read_programs();
    show_programs(p.text, p.built, p.doubles, p.two_d);
}

// the button: starts the builds, or stops them
void SetupDialog::start_build() {
    if (build_) {
        kill_build();
        build_log_->appendPlainText("Stopped");
        build_ended();
        return;
    }
    build_queue_ = build_commands();
    run_next_build();
}

void SetupDialog::build_ended() {
    if (build_) build_->deleteLater();
    build_ = nullptr;
    build_btn_->setText("Build the programs");
    busy();
    programs();
}

void SetupDialog::run_next_build() {
    if (build_queue_.empty()) {
        build_ended();
        return;
    }
    const auto cmd = build_queue_.front();
    build_queue_.erase(build_queue_.begin());
    build_log_->appendPlainText(qs("$ " + joined(cmd)));
    if (build_) build_->deleteLater();
    build_ = new QProcess(this);
    QProcess* proc = build_;
    proc->setWorkingDirectory(qs(jobs::places().repo));
    proc->setProcessChannelMode(QProcess::MergedChannels);
#ifdef Q_OS_UNIX
    proc->setChildProcessModifier([] { ::setpgid(0, 0); });        // (a group of its own: kill_build)
#endif
    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        build_log_->appendPlainText(strip_right(QString::fromUtf8(proc->readAllStandardOutput())));
    });
    connect(proc, &QProcess::finished, this, [this, proc](int code, QProcess::ExitStatus) {
        if (build_ != proc) return;
        build_log_->appendPlainText(code == 0 ? QString("Build finished") : QString("Build failed (exit code %1)").arg(code));
        if (code != 0) build_queue_.clear();
        run_next_build();
    });
    // 'finished' never comes for a program that cannot start (no make on a fresh machine): say so and free the button
    connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || build_ != proc) return;
#ifdef __APPLE__
        const QString how = ". Install the Xcode command-line tools: xcode-select --install";
#else
        const QString how;
#endif
        build_log_->appendPlainText("Cannot start " + proc->program() + ": " + proc->errorString() + how);
        build_queue_.clear();
        build_ended();
    });
    build_btn_->setText("Stop the build");
    busy();
    proc->start(qs(cmd[0]), args_of(cmd));
}

// make and every compiler it started (killing make alone leaves its compilers running)
void SetupDialog::kill_build() {
    if (!build_) return;
    QProcess* proc = build_;
    build_ = nullptr;
    build_queue_.clear();
    if (const qint64 pid = proc->processId(); pid > 0) {
        const auto tree = process_tree(pid);
        for (const int sig : {SIGTERM, SIGKILL}) {           // (asked first: make and the compilers take half-written files away)
            for (auto it = tree.rbegin(); it != tree.rend(); ++it) ::kill(static_cast<pid_t>(*it), sig);
#ifdef Q_OS_UNIX
            ::kill(-static_cast<pid_t>(pid), sig);           // (a compiler that began since the list was made)
#endif
            if (proc->waitForFinished(3000)) break;
        }
    }
    proc->kill();
    proc->waitForFinished(3000);
}

// ------------------------------------------------------------------------------------------------ key, finish
// the key typed in, if any; false when it could not be saved: its page says why
bool SetupDialog::save_key() {
    if (key_->text().trimmed().isEmpty()) return true;
    try {
        jobs::save_api_key(ss(key_->text()));
    } catch (const std::exception& e) {
        show_page(KEY);
        key_state_->setText(qs(std::string("Not saved: ") + e.what()));
        return false;
    }
    key_->clear();
    return true;
}

// why there is no folder at 'path' after create_directories (whose error for a file in the way is another on every system)
static std::string no_folder(const std::string& path, const std::error_code& ec) {
    std::error_code none;
    for (std::filesystem::path p(path); p.has_relative_path(); p = p.parent_path())
        if (std::filesystem::exists(p, none)) {
            if (std::filesystem::is_directory(p, none)) break;
            return p == path ? "it is a file, not a folder" : "'" + p.filename().generic_string() + "' is a file, not a folder";
        }
    return ec ? ec.message() : "not a folder";
}

std::string SetupDialog::data_root() const { return expanded(ss(root_->text().trimmed())); }

void SetupDialog::finish() {
    const std::string root = data_root();
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec || !is_dir(root)) {
        show_page(0);
        root_info_->setText(qs("Cannot create it: " + no_folder(root, ec)));
        return;
    }
    run_demo = demo_->isChecked();
    accept();
}

QString SetupDialog::said() const { return cache_info_->text(); }

AppSettings SetupDialog::settings() const {
    if (first_) return was_;
    return {{typed(scratch_), typed(tess_), typed(figures_)}, typed(monofonic_), notify_->isChecked()};
}

// the folders chosen on the Folders page are there, or are made (the cache folder: move_cache)
bool SetupDialog::make_folders() {
    for (const FolderRow& r : rows_) {
        const std::string text = typed(r.edit), path = expanded(text);
        if (r.edit == cache_dir_ || text.empty() || text == r.was) continue;
        std::error_code ec;
        std::string why;
        if ((r.edit == scratch_ || r.edit == tess_) && on_icloud(path)) {
            why = "it is on iCloud Drive: choose a folder on a local disk";
        } else {
            std::filesystem::create_directories(path, ec);
            if (ec || !is_dir(path)) why = no_folder(path, ec);
            else if (access(path.c_str(), W_OK) != 0) why = "it cannot be written to";
        }
        if (why.empty()) continue;
        show_page(FOLDERS);
        cache_info_->setText("Cannot use the " + r.name + ": " + qs(why));
        return false;
    }
    return true;
}

void SetupDialog::accept() {
    if (first_) return QDialog::accept();
    if (build_ || cache_proc_) return;
    cache_info_->setText("");
    if (!make_folders() || !save_key()) return;
    if (const std::string to = typed(cache_dir_); !to.empty() && to != cache_was_) return move_cache();
    QDialog::accept();
}

void SetupDialog::reject() {
    if (!build_ && !cache_proc_) QDialog::reject();
}

}  // namespace lamina::app
