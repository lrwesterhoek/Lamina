// First-run setup (setup_wizard.py SetupDialog), page by page and word for word; the programs' status is read in a
// thread (each binary's --version and the Python's imports can take seconds: the dialog never freezes on them).
#include "setup_dialog.h"

#include <signal.h>
#include "../posix_compat.h"

#include <filesystem>
#include <thread>

#include <QApplication>
#include <QCheckBox>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QPointer>
#include <QProcess>
#include <QPushButton>
#include <QStackedWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
#include "../analysis/proc.h"
#include "../analysis/util.h"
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
        lines.push_back((s.ok ? "✔ " : "✖ ") + s.text);
        both = both && s.ok;
    }
    const auto lam = jobs::lamina_status();
    lines.push_back((lam.ok ? "✔ " : "✖ ") + lam.text);
    p.built = both && lam.ok;
    p.doubles = p.two_d = true;
    for (const char* name : jobs::kDoubleBinaries) {
        const auto s = jobs::binary_status(name);
        lines.push_back((s.ok ? "✔ " : "○ ") + s.text);
        p.doubles = p.doubles && s.ok;
    }
    for (const char* name : jobs::kTwoDBinaries) {
        const auto s = jobs::binary_status(name);
        lines.push_back((s.ok ? "✔ " : "○ ") + s.text);
        p.two_d = p.two_d && s.ok;
    }
    const auto py = jobs::python_status();
    lines.push_back((py.ok ? "✔ " : "⚠ ") + py.text);
    lines.push_back(!lamina::which("wget").empty()
                        ? "✔ wget found"
                        : "⚠ wget not found (only needed for TNG downloads: brew install wget)");
    for (size_t i = 0; i < lines.size(); i++) p.text += (i ? "\n" : "") + lines[i];
    return p;
}

}  // namespace

SetupDialog::SetupDialog(QWidget* parent, const std::string& data_root) : QDialog(parent) {
    setWindowTitle("Set up Lamina");
    resize(720, 520);
    auto* v = new QVBoxLayout(this);
    step_ = new QLabel("");
    step_->setStyleSheet("color: gray");
    v->addWidget(step_);
    pages_ = new QStackedWidget;
    v->addWidget(pages_, 1);
    auto* nav = new QHBoxLayout;
    skip_ = new QPushButton("Skip setup");
    connect(skip_, &QPushButton::clicked, this, [this] { reject(); });
    back_ = new QPushButton("Back");
    connect(back_, &QPushButton::clicked, this, [this] { go(-1); });
    next_ = new QPushButton("Next");
    next_->setDefault(true);
    connect(next_, &QPushButton::clicked, this, [this] { go(+1); });
    nav->addWidget(skip_);
    nav->addStretch(1);
    nav->addWidget(back_);
    nav->addWidget(next_);
    v->addLayout(nav);

    for (QWidget* page : {build_root_page(data_root), build_programs_page(), build_key_page(), build_demo_page()})
        pages_->addWidget(page);
    root_note();
    go(0);
}

SetupDialog::~SetupDialog() { ++programs_gen_; }

// ------------------------------------------------------------------------------------------------ pages
QWidget* SetupDialog::build_root_page(const std::string& data_root) {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    pv->addWidget(title("Where should simulations and results live?"));
    pv->addWidget(text_label(
        "The launcher keeps every simulation in its own folder under one data folder "
        "(e.g. <data>/TNG100/TNG100-3-Dark/snapdir_099/…), with the grids next to their snapshots. "
        "Grids are large (a 512³ run is ~5-8 GB with the default fields, ~25 GB with all of them): pick a disk "
        "with room; an external disk is fine. Your own snapshot files can live anywhere."));
    auto* row = new QHBoxLayout;
    const bool there = is_dir(expanded(data_root));
    root_ = new QLineEdit(qs(!data_root.empty() && there ? data_root : expanded("~") + "/DTFE-data"));
    connect(root_, &QLineEdit::textChanged, this, [this] { root_note(); });
    row->addWidget(root_, 1);
    auto* b = new QToolButton;
    b->setText("…");
    connect(b, &QToolButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, "Data folder", root_->text());
        if (!d.isEmpty()) root_->setText(d);
    });
    row->addWidget(b);
    pv->addLayout(row);
    root_info_ = text_label("");
    pv->addWidget(root_info_);
    if (!data_root.empty() && !there)
        pv->addWidget(text_label(qs("(The configured folder " + data_root +
                                    " is not there right now. An external disk that is unplugged? Choose it again "
                                    "once it is connected.)")));
    // the analysis caches out of iCloud Drive: offered only while the repository is synced AND the caches are still
    // inside it; the move is analyze.py's own, run as a process so a gigabyte of copying never freezes the dialog
    const auto offer = jobs::icloud_cache_offer();
    cache_box_ = new QWidget;
    auto* cv = new QVBoxLayout(cache_box_);
    cv->setContentsMargins(0, kSectionGap, 0, 0);
    cv->addWidget(text_label(qs(
        "This repository is in iCloud Drive, which uploads every file in it. The analysis caches (void catalogues, "
        "slices; now in " + jobs::analysis_cache_dir() +
        ") are rewritten whenever a catalogue is rebuilt: kept outside iCloud they are neither uploaded nor evicted. "
        "Every script and the launcher then use the new folder (the setting is saved for you).")));
    auto* crow = new QHBoxLayout;
    cache_dir_ = new QLineEdit(qs(offer ? *offer : jobs::local_cache_dir()));
    crow->addWidget(cache_dir_, 1);
    auto* cb = new QToolButton;
    cb->setText("…");
    connect(cb, &QToolButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, "Cache folder", cache_dir_->text());
        if (!d.isEmpty()) cache_dir_->setText(d);
    });
    crow->addWidget(cb);
    cache_btn_ = new QPushButton("Move the caches there");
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

QWidget* SetupDialog::build_programs_page() {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    pv->addWidget(title("The programs"));
    prog_info_ = new QLabel("");
    prog_info_->setWordWrap(true);
    prog_info_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    pv->addWidget(prog_info_);
    auto* row = new QHBoxLayout;
    build_btn_ = new QPushButton("Build the programs");
    connect(build_btn_, &QPushButton::clicked, this, [this] { start_build(); });
    row->addWidget(build_btn_);
    build_note_ = text_label("");
    row->addWidget(build_note_, 1);
    pv->addLayout(row);
    build_double_ = new QCheckBox("Also build the double-precision pair (every position and field in float64; about "
                                  "twice the memory per run; picked per run on the Grids tab for a file of your own)");
    connect(build_double_, &QCheckBox::toggled, this, [this] { build_note(); });
    pv->addWidget(build_double_);
    build_2d_ = new QCheckBox("Also build the 2D programs (for snapshots in a plane, whose coordinates have two "
                              "columns; CPU only; picked per run with the dimensions setting)");
    connect(build_2d_, &QCheckBox::toggled, this, [this] { build_note(); });
    pv->addWidget(build_2d_);
    build_note();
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
        build_note_->setText("These programs came with this installation of Lamina; a newer version comes with "
                             "the next installer.");
    }
    return p;
}

QWidget* SetupDialog::build_key_page() {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    pv->addWidget(title("IllustrisTNG downloads (optional)"));
    pv->addWidget(text_label(qs(std::string("Downloading TNG data needs a free API key (") + kTngRegister +
                                "; it is shown on your account page). It is saved to " + jobs::api_key_file() +
                                ", readable only by you, and never shown or put on a command line. Skip this if you "
                                "use your own snapshots.")));
    key_state_ = text_label("");
    pv->addWidget(key_state_);
    auto* row = new QHBoxLayout;
    key_ = new QLineEdit;
    key_->setEchoMode(QLineEdit::Password);
    key_->setPlaceholderText("paste the API key");
    row->addWidget(key_, 1);
    key_btn_ = new QPushButton("Save key");
    connect(key_btn_, &QPushButton::clicked, this, [this] { save_key(); });
    row->addWidget(key_btn_);
    pv->addLayout(row);
    pv->addStretch(1);
    return p;
}

QWidget* SetupDialog::build_demo_page() {
    auto* p = new QWidget;
    auto* pv = new QVBoxLayout(p);
    pv->addWidget(title("Try it"));
    pv->addWidget(text_label(qs(
        "The demo makes a small synthetic simulation (32³ particles on crossed Zel'dovich waves, folded into 1, "
        "3, 9 or 27 streams), runs PS-DTFE on it (a short run, at Exact) and opens the result in the Explore tab, "
        "where a click on the map lists the streams at that point. It writes to " +
        jobs::custom_out_default() + "/demo.")));
    demo_ = new QCheckBox("Run the demo when I finish");
    demo_->setChecked(true);
    pv->addWidget(demo_);
    pv->addStretch(1);
    return p;
}

// ------------------------------------------------------------------------------------------------ navigation
void SetupDialog::go(int delta) {
    int i = pages_->currentIndex() + delta;
    if (i >= pages_->count()) {
        finish();
        return;
    }
    i = std::max(0, i);
    pages_->setCurrentIndex(i);
    step_->setText(QString("Step %1 of %2").arg(i + 1).arg(pages_->count()));
    back_->setEnabled(i > 0);
    next_->setText(i == pages_->count() - 1 ? "Finish" : "Next");
    if (i == 1) programs();
    if (i == 2) key_state_->setText(jobs::api_key_available() ? "A key is already saved." : "No key saved yet.");
}

void SetupDialog::root_note() {
    const std::string root = expanded(ss(root_->text().trimmed()));
    QString info;
    if (is_dir(root)) {
        const auto sims = jobs::simulations(root);
        struct statvfs st {};
        const double free_gb = ::statvfs(root.c_str(), &st) == 0 ? double(st.f_bavail) * double(st.f_frsize) / 1e9 : 0.0;
        std::string t = "found: " + std::to_string(sims.size()) + " simulation" + (sims.size() != 1 ? "s" : "");
        if (!sims.empty()) {
            std::string list;
            for (size_t k = 0; k < sims.size() && k < 5; k++) list += (k ? ", " : "") + sims[k];
            t += " (" + list + (sims.size() > 5 ? "…" : "") + ")";
        }
        char gb[64];
        std::snprintf(gb, sizeof gb, " · %.0f GB free", free_gb);
        info = qs(t + gb);
    } else {
        info = "does not exist yet: it will be created";
    }
    if (root.find("Mobile Documents") != std::string::npos)
        info += " · ⚠ this is iCloud Drive: grids of tens of GB would be synced, so a local or external disk "
                "is better";
    root_info_->setText(info);
}

// ------------------------------------------------------------------------------------------------ the caches
void SetupDialog::move_cache() {
    if (cache_proc_) return;
    const std::string folder = ss(cache_dir_->text().trimmed());
    if (folder.empty()) {
        cache_info_->setText("choose a folder first");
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
        cache_info_->setText(qs("cannot start " + jobs::analysis_python() + ": ") + proc->errorString());
        cache_proc_ = nullptr;
        proc->deleteLater();
        cache_btn_->setEnabled(true);
    });
    cache_btn_->setEnabled(false);
    cache_info_->setText("moving the caches (copied and verified before the old ones are removed)…");
    proc->start(qs(cmd[0]), args_of(cmd));
}

void SetupDialog::cache_done(int code) {
    if (cache_proc_) cache_proc_->deleteLater();
    cache_proc_ = nullptr;
    const auto& lines = cache_out_;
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
        cache_info_->setText("not moved: " + (why.isEmpty() ? tail.join("\n") : why.join(" ")));
        cache_btn_->setEnabled(true);
    }
}

// ------------------------------------------------------------------------------------------------ the programs
std::vector<std::vector<std::string>> SetupDialog::build_commands() const {
    std::vector<std::vector<std::string>> c = {jobs::build_command()};
    if (build_double_->isChecked()) c.push_back(jobs::build_command(true));
    if (build_2d_->isChecked()) c.push_back(jobs::build_command(false, 2));
    return c;
}

void SetupDialog::build_note() {
    if (build_btn_->isHidden()) return;     // an installed app: the note says where its programs came from
    std::string runs;
    for (const auto& c : build_commands()) runs += (runs.empty() ? "" : "; then ") + joined(c);
    build_note_->setText(qs("runs: " + runs +
                            "   (a few minutes each; needs CGAL, Boost, FFTW, HDF5, GSL; scripts/install.sh installs "
                            "them)"));
}

void SetupDialog::show_programs(const std::string& text, bool built, bool doubles, bool two_d) {
    prog_info_->setText(qs(text));
    build_btn_->setText(built ? "Rebuild the programs" : "Build the programs");
    if (doubles && !build_double_->isChecked()) build_double_->setChecked(true);   // a pair that exists is kept up to date
    if (two_d && !build_2d_->isChecked()) build_2d_->setChecked(true);
}

void SetupDialog::programs() {
    const int gen = ++programs_gen_;
    if (prog_info_->text().isEmpty()) prog_info_->setText("checking the programs…");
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

void SetupDialog::start_build() {
    if (build_) return;
    build_queue_ = build_commands();
    run_next_build();
}

void SetupDialog::run_next_build() {
    if (build_queue_.empty()) {
        if (build_) build_->deleteLater();
        build_ = nullptr;
        build_btn_->setEnabled(true);
        programs();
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
    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        build_log_->appendPlainText(strip_right(QString::fromUtf8(proc->readAllStandardOutput())));
    });
    connect(proc, &QProcess::finished, this, [this, proc](int code, QProcess::ExitStatus) {
        if (build_ != proc) return;
        build_log_->appendPlainText(QString("make finished with exit code %1").arg(code));
        if (code != 0) build_queue_.clear();
        run_next_build();
    });
    // 'finished' never comes for a program that cannot start (no make on a fresh machine): say so and free the button
    connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || build_ != proc) return;
        build_log_->appendPlainText("cannot start " + proc->program() + ": " + proc->errorString() +
                                    " (install the Xcode command-line tools: in a terminal, run xcode-select with its "
                                    "install option and click Install in the dialog; the README's Install section has "
                                    "the line)");
        build_queue_.clear();
        proc->deleteLater();
        build_ = nullptr;
        build_btn_->setEnabled(true);
        programs();
    });
    build_btn_->setEnabled(false);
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
        for (auto it = tree.rbegin(); it != tree.rend(); ++it) ::kill(static_cast<pid_t>(*it), SIGKILL);
    }
    proc->kill();
    proc->waitForFinished(3000);
}

// ------------------------------------------------------------------------------------------------ key, finish
void SetupDialog::save_key() {
    try {
        jobs::save_api_key(ss(key_->text()));
    } catch (const std::exception& e) {
        key_state_->setText(qs(std::string("not saved: ") + e.what()));
        return;
    }
    key_->clear();
    key_state_->setText(qs("Saved to " + jobs::api_key_file() + " (readable only by you)."));
}

std::string SetupDialog::data_root() const { return expanded(ss(root_->text().trimmed())); }

void SetupDialog::finish() {
    const std::string root = data_root();
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec || !is_dir(root)) {
        pages_->setCurrentIndex(0);
        root_info_->setText(qs("cannot create it: " + (ec ? ec.message() : std::string("not a folder"))));
        return;
    }
    run_demo = demo_->isChecked();
    accept();
}

void SetupDialog::reject() {
    if (cache_proc_) cache_proc_->waitForFinished(-1);   // a move is waited for, never killed mid-way
    kill_build();
    QDialog::reject();
}

}  // namespace lamina::app
