// The run panel (see run_panel.h).
#include "run_panel.h"

#include <csignal>
#include <filesystem>
#include <cstdlib>
#include <map>
#include <sstream>

#include <QApplication>
#include <QCheckBox>
#include <QListWidgetItem>
#include <QClipboard>
#include <QFontDatabase>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProcessEnvironment>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollBar>
#include <QTabWidget>
#include <QTextCursor>
#include <QTextDocument>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include "../analysis/machine.h"
#include "../analysis/proc.h"
#include "../analysis/runlog.h"
#include "../env_knobs.h"

namespace lamina::app {

namespace {

QString qs(const std::string& s) { return QString::fromStdString(s); }

QFont mono() {
    QFont f = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    f.setPointSize(11);
    return f;
}

QLabel* note(const QString& text = {}) {
    auto* l = new QLabel(text);
    l->setWordWrap(true);
    l->setStyleSheet("color: gray");
    return l;
}

// app.py PROBLEM_LINES: the log's 'next problem'
const char* kProblemLines = R"((?i)\berror\b|\bwarning\b|failed|mismatch|out of memory|^!! )";

// {pid: start time as ps prints it} for the live ones; nullopt when ps cannot say
std::optional<std::map<int64_t, std::string>> start_times(const std::vector<int64_t>& pids) {
    std::map<int64_t, std::string> out;
    if (pids.empty()) return out;
    std::string list;
    for (size_t i = 0; i < pids.size(); i++) list += (i ? "," : "") + std::to_string(pids[i]);
    const auto text = run_capture({"ps", "-o", "pid=,lstart=", "-p", list}, 5.0);
    if (!text) return std::nullopt;
    std::istringstream in(*text);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        int64_t pid = 0;
        if (!(ls >> pid)) continue;
        std::string rest;
        std::getline(ls, rest);
        out[pid] = jobrun::py_strip(rest);
    }
    return out;
}

// SIGKILL what is left of a stopped run's tree: only a pid that is still the same process (its start time unchanged)
void kill_leftovers(const std::vector<int64_t>& pids, const std::optional<std::map<int64_t, std::string>>& started) {
    const auto now = started ? start_times(pids) : std::nullopt;
    for (const int64_t pid : pids) {
        if (started && now) {
            auto a = started->find(pid);
            auto b = now->find(pid);
            if (a == started->end() || b == now->end() || a->second != b->second) continue;
        }
        ::kill(static_cast<pid_t>(pid), SIGKILL);
    }
}

}  // namespace

std::vector<std::string> notify_command(const std::string& title, const std::string& text) {
#ifdef __APPLE__
    if (!which("osascript").empty()) {
        auto esc = [](const std::string& s) {
            std::string o;
            for (char c : s) {
                if (c == '\\' || c == '"') o += '\\';
                o += c;
            }
            return o;
        };
        return {"osascript", "-e", "display notification \"" + esc(text) + "\" with title \"" + esc(title) + "\""};
    }
#endif
    if (!which("notify-send").empty()) return {"notify-send", title, text};
    return {};
}

std::vector<int64_t> process_tree(int64_t pid) {
    std::multimap<int64_t, int64_t> kids;
    if (const auto text = run_capture({"ps", "-A", "-o", "pid=,ppid="}, 5.0)) {
        std::istringstream in(*text);
        int64_t p = 0, pp = 0;
        while (in >> p >> pp) kids.emplace(pp, p);
    }
    std::vector<int64_t> out, todo{pid};
    while (!todo.empty()) {
        const int64_t p = todo.back();
        todo.pop_back();
        out.push_back(p);
        auto [a, b] = kids.equal_range(p);
        for (auto it = a; it != b; ++it) todo.push_back(it->second);
    }
    return out;
}

RunPanel::RunPanel(QWidget* parent) : QWidget(parent) {
    auto* v = new QVBoxLayout(this);
    // the exact commands a run executes: hidden unless asked for (View > Show Commands)
    cmd_box_ = new QWidget;
    auto* cb = new QVBoxLayout(cmd_box_);
    cb->setContentsMargins(0, 0, 0, 0);
    auto* head = new QHBoxLayout;
    cmd_title_ = new QLabel("");
    cmd_title_->setStyleSheet("font-weight: bold");
    head->addWidget(cmd_title_, 1);
    auto* copy = new QPushButton("Copy");
    copy->setToolTip("Copy the commands, to run them in a terminal");
    connect(copy, &QPushButton::clicked, this, [this] { if (on_copy_commands) on_copy_commands(); });
    head->addWidget(copy);
    export_btn_ = new QPushButton(QString::fromUtf8("Export\u2026"));
    export_btn_->setToolTip("Save the commands as a bash script, or as a SLURM job for a cluster");
    connect(export_btn_, &QPushButton::clicked, this, [this] { if (on_export) on_export(); });
    head->addWidget(export_btn_);
    auto* hide = new QPushButton("Hide");
    connect(hide, &QPushButton::clicked, this, [this] {
        if (on_show_commands) on_show_commands(false);
        else cmd_box_->setVisible(false);
    });
    head->addWidget(hide);
    cb->addLayout(head);
    cmd_view_ = new QPlainTextEdit;
    cmd_view_->setReadOnly(true);
    QFont f = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    f.setPointSize(11);
    cmd_view_->setFont(f);
    cmd_view_->setMaximumHeight(130);
    cb->addWidget(cmd_view_);
    cmd_box_->setVisible(false);
    v->addWidget(cmd_box_);

    v->addWidget(new QLabel("<b>Checks</b>"));
    checks_ = new QListWidget;
    checks_->setMaximumHeight(110);
    checks_->setWordWrap(true);
    v->addWidget(checks_);
    estimate_ = note();
    v->addWidget(estimate_);

    auto* buttons = new QHBoxLayout;
    run_btn_ = new QPushButton("Run");
    run_btn_->setDefault(true);
    queue_btn_ = new QPushButton("Add to queue");
    mem_btn_ = new QPushButton("Check memory");
    mem_btn_->setToolTip("Ask the binary's auto-tuner what this run needs per snapshot, against this machine's\n"
                         "memory budget: it reads each snapshot and computes nothing.\n\n"
                         "It also says how it would split the work (the partitions and how many run at once).");
    stop_btn_ = new QPushButton("Stop");
    stop_btn_->setEnabled(false);
    status_ = new QLabel("Idle");
    for (auto* b : {run_btn_, queue_btn_, mem_btn_, stop_btn_}) buttons->addWidget(b);
    buttons->addWidget(status_, 1);
    v->addLayout(buttons);
    connect(run_btn_, &QPushButton::clicked, this, [this] { if (on_run) on_run(); });
    connect(queue_btn_, &QPushButton::clicked, this, [this] { if (on_enqueue) on_enqueue(); });
    connect(mem_btn_, &QPushButton::clicked, this, [this] { if (on_check_memory) on_check_memory(); });
    connect(stop_btn_, &QPushButton::clicked, this, [this] { stop(); });

    auto* prog = new QHBoxLayout;
    snap_label_ = new QLabel("");
    bar_ = new QProgressBar;
    bar_->setRange(0, 1);
    bar_->setValue(0);
    bar_->setFormat("");
    eta_ = new QLabel("");
    clock_ = new QLabel("");
    clock_->setStyleSheet("color: gray");
    clock_timer_ = new QTimer(this);
    clock_timer_->setInterval(1000);
    connect(clock_timer_, &QTimer::timeout, this, [this] {
        if (!run_) return;
        run_->tick();
        clock_->setText(qs(run_->panel().clock));
    });
    prog->addWidget(snap_label_);
    prog->addWidget(bar_, 1);
    prog->addWidget(eta_);
    prog->addWidget(clock_);
    v->addLayout(prog);

    banner_ = new QFrame;
    banner_->setFrameShape(QFrame::StyledPanel);
    banner_->setObjectName("banner");       // (its colour for itself only: a label is a QFrame too)
    banner_->setStyleSheet("QFrame#banner { background: rgba(198, 40, 40, 0.08); }");
    auto* bl = new QVBoxLayout(banner_);
    banner_text_ = new QLabel("");
    banner_text_->setWordWrap(true);
    banner_text_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    bl->addWidget(banner_text_);
    banner_buttons_ = new QHBoxLayout;
    bl->addLayout(banner_buttons_);
    banner_->hide();
    v->addWidget(banner_);

    results_ = new QTabWidget;
    log_ = new QPlainTextEdit;
    log_->setReadOnly(true);
    log_->setFont(mono());
    log_->setMaximumBlockCount(20000);
    follow_end(log_);
    results_->addTab(log_, "Log");
    queue_tab_ = build_queue_tab();
    results_->addTab(queue_tab_, "Queue");
    results_->setCornerWidget(build_log_find(), Qt::TopRightCorner);
    v->addWidget(results_, 1);
}

void follow_end(QPlainTextEdit* log) {
    // (Qt's own way goes by the last line's place, which Qt 6.4 knows only after it has drawn the text)
    QScrollBar* bar = log->verticalScrollBar();
    auto at_end = std::make_shared<bool>(true);
    QObject::connect(bar, &QScrollBar::valueChanged, log, [bar, at_end](int v) { *at_end = v >= bar->maximum(); });
    QObject::connect(bar, &QScrollBar::rangeChanged, log, [bar, at_end](int, int last) { if (*at_end) bar->setValue(last); });
}

RunPanel::~RunPanel() {
    if (proc_) {
        proc_->disconnect();
        proc_->kill();
        proc_->waitForFinished(2000);
    }
}

QWidget* RunPanel::build_log_find() {
    auto* w = new QWidget;
    auto* h = new QHBoxLayout(w);
    h->setContentsMargins(0, 0, 4, 0);
    find_ = new QLineEdit;
    find_->setPlaceholderText("Find in the log");
    find_->setClearButtonEnabled(true);
    find_->setMaximumWidth(220);
    connect(find_, &QLineEdit::returnPressed, this, [this] { find_in_log(find_->text()); });
    connect(find_, &QLineEdit::textChanged, this, [this] { find_count_->setText(""); });
    h->addWidget(find_);
    struct B {
        const char* text;
        const char* tip;
        std::function<void()> fn;
    };
    for (const B& b : {B{"\xE2\x96\xB2", "Previous match", [this] { find_in_log(find_->text(), true); }},
                       B{"\xE2\x96\xBC", "Next match (Enter)", [this] { find_in_log(find_->text()); }},
                       B{"!", "Next error, warning or failure", [this] { find_in_log(kProblemLines, false, true); }}}) {
        auto* t = new QToolButton;
        t->setText(b.text);
        t->setToolTip(b.tip);
        connect(t, &QToolButton::clicked, this, b.fn);
        h->addWidget(t);
    }
    find_count_ = new QLabel("");
    find_count_->setStyleSheet("color: gray");
    h->addWidget(find_count_);
    return w;
}

bool RunPanel::find_in_log(const QString& text, bool back, bool regex) {
    if (text.isEmpty()) return false;
    results_->setCurrentWidget(log_);
    QString pat = regex ? text : QRegularExpression::escape(text);
    QRegularExpression::PatternOptions opts =
        QRegularExpression::MultilineOption | QRegularExpression::CaseInsensitiveOption;
    if (pat.startsWith("(?i)")) pat = pat.mid(4);         // (Python's inline flag: the option above says the same)
    const QRegularExpression re(pat, opts);
    if (!re.match(log_->toPlainText()).hasMatch()) {
        find_count_->setText("no match");
        return false;
    }
    const QTextDocument::FindFlags flags = back ? QTextDocument::FindBackward : QTextDocument::FindFlags();
    bool found = log_->find(re, flags);
    if (!found) {
        QTextCursor c = log_->textCursor();
        c.movePosition(back ? QTextCursor::End : QTextCursor::Start);
        log_->setTextCursor(c);
        found = log_->find(re, flags);
    }
    const QString doc = log_->toPlainText();
    std::vector<qsizetype> starts;
    for (auto it = re.globalMatch(doc); it.hasNext();) starts.push_back(it.next().capturedStart());
    if (found) {
        int k = 1;
        for (auto s : starts)
            if (s < log_->textCursor().selectionStart()) k++;
        find_count_->setText(QString("%1 of %2").arg(k).arg(starts.size()));
        log_->centerCursor();
    } else {
        find_count_->setText("no match");
    }
    return found;
}

void RunPanel::apply() {
    if (!run_) return;
    const auto& p = run_->panel();
    status_->setText(qs(p.status));
    snap_label_->setText(qs(p.snap_label));
    eta_->setText(qs(p.eta));
    clock_->setText(qs(p.clock));
    const bool busy = running();
    run_btn_->setEnabled(!busy);
    stop_btn_->setEnabled(busy);
}

bool RunPanel::start(JobToRun job, QueuedPtr qjob) {
    if (running() || job.steps.empty()) return false;
    run_ = std::make_unique<jobrun::Run>(std::move(job.steps), job.grids_sim, job.total_snaps, job.total_known,
                                         job.per_snap_prior);
    run_->append_log = [this](const std::string& t) { log_->appendPlainText(qs(t)); };
    run_->log_path_changed = [this] { last_log_path_ = run_->last_log_path(); };
    run_->bar_range = [this](int64_t lo, int64_t hi) { bar_->setRange(int(lo), int(hi)); };
    run_->bar_value = [this](int64_t v) { bar_->setValue(int(v)); };
    run_->bar_format = [this](const std::string& f) { bar_->setFormat(qs(f)); };
    banner_->hide();
    current_job_ = qjob;
    if (!job.kind.empty()) {
        last_job_ = job;
        last_job_.steps.clear();
    }
    if (!qjob) {
        log_->clear();
    } else {
        const std::string rule(72, '=');
        log_->appendPlainText(QString(log_->document()->blockCount() > 1 ? "\n" : "") + qs(rule) + "\nQueue job " +
                              QString::number(queue_index(qjob) + 1) + "/" + QString::number(queue_.size()) + ": " +
                              qs(qjob->title) + "\n" + qs(rule));
    }
    results_->setCurrentWidget(log_);
    run_->begin();
    clock_timer_->start();
    apply();
    if (on_state) on_state();
    next_step();
    return true;
}

void RunPanel::next_step() {
    if (!run_) return;
    const jobrun::Next n = run_->next();
    apply();
    if (n.finished) {
        finish_job();
        return;
    }
    start_step(n.index);
}

void RunPanel::start_step(int i) {
    const jobs::Step& st = run_->steps()[size_t(i)];
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    // a pipe makes Python block-buffer print(): a plot, analysis or merge step would show nothing until it exits
    env.insert("PYTHONUNBUFFERED", "1");
    for (const auto& [k, val] : st.env.items()) env.insert(qs(k), qs(val));
    auto* p = new QProcess(this);
    proc_ = p;
    p->setProcessEnvironment(env);
    p->setWorkingDirectory(qs(jobs::places().repo));
    p->setProcessChannelMode(QProcess::MergedChannels);
    connect(p, &QProcess::readyReadStandardOutput, this, [this, p] {
        if (proc_ != p) return;
        const QByteArray b = p->readAllStandardOutput();
        run_->output(std::string_view(b.constData(), size_t(b.size())));
        apply();
    });
    connect(p, &QProcess::finished, this, [this, p](int code, QProcess::ExitStatus status) {
        if (proc_ != p) return;
        const QByteArray b = p->readAllStandardOutput();
        if (!b.isEmpty()) run_->output(std::string_view(b.constData(), size_t(b.size())));
        run_->finished(code, status == QProcess::NormalExit);
        proc_ = nullptr;
        p->deleteLater();
        apply();
        next_step();
    });
    connect(p, &QProcess::errorOccurred, this, [this, p](QProcess::ProcessError err) {
        if (err != QProcess::FailedToStart || proc_ != p) return;
        run_->failed_to_start(p->errorString().toStdString());
        proc_ = nullptr;
        p->deleteLater();
        apply();
        QTimer::singleShot(0, this, [this] { next_step(); });
    });
    connect(p, &QProcess::started, this, [st, p] {
        const auto cmd = jobrun::keep_awake_argv(st.argv, p->processId());
        if (cmd.empty()) return;
        QStringList args;
        for (size_t k = 1; k < cmd.size(); k++) args << qs(cmd[k]);
        QProcess::startDetached(qs(cmd[0]), args);
    });
    QStringList args;
    for (size_t k = 1; k < st.argv.size(); k++) args << qs(st.argv[k]);
    p->start(qs(st.argv[0]), args);
}

void RunPanel::finish_job() {
    clock_timer_->stop();
    const jobrun::Finish f = run_->finish();
    apply();
    if (!f.failed_codes.empty() && !f.stopped) show_banner(f.diagnoses);
    last_log_path_ = run_->last_log_path();
    const std::string summary = run_->summary();
    const int64_t problems = run_->problems();
    const bool stopping = run_->stopping();
    const std::string status = run_->panel().status;
    run_.reset();
    QueuedPtr qjob = current_job_;
    current_job_.reset();
    if (qjob) {
        const int n = f.steps, ok = f.ok;
        qjob->state = stopping ? "stopped" : ok == n ? "done" : "failed";
        qjob->note = (!summary.empty() ? summary : std::to_string(ok) + "/" + std::to_string(n) + " steps OK") +
                     (problems ? ", " + std::to_string(problems) + " problem line" + (problems > 1 ? "s" : "") +
                                     " in the log"
                               : "") +
                     (f.took.empty() ? "" : ", took " + f.took);
        save_queue();
        refresh_queue();
    }
    if (queue_running_) {
        if (stopping) {
            queue_running_ = false;
            status_->setText("Stopped; the queue is paused");
        } else if (qjob && qjob->state == "failed" && q_stop_on_fail_->isChecked()) {
            queue_running_ = false;
            status_->setText(qs("Queue stopped: '" + qjob->title + "' failed"));
            notify("Queue stopped", "'" + qjob->title + "' failed after " + f.took);
        } else {
            QTimer::singleShot(0, this, [this] { next_queued(); });
        }
    } else if (!f.notify_title.empty()) {
        notify(f.notify_title, f.notify_text);
    }
    (void)status;
    run_btn_->setEnabled(true);
    stop_btn_->setEnabled(false);
    queue_buttons();
    if (on_finished) on_finished(f);
    if (on_state) on_state();
}

void RunPanel::stop() {
    if (!proc_ || !run_) {
        if (queue_running_ && !run_) {     // waiting for another run: just stop waiting
            queue_running_ = false;
            status_->setText("Queue paused");
            refresh_queue();
        }
        return;
    }
    run_->stop();
    const std::vector<int64_t> tree = process_tree(proc_->processId());
    for (auto it = tree.rbegin(); it != tree.rend(); ++it) ::kill(static_cast<pid_t>(*it), SIGTERM);   // deepest first
    proc_->terminate();
    // after a grace period, force every process of the run that is still there (a pid reused meanwhile is not ours)
    const auto started = start_times(tree);
    QTimer::singleShot(5000, this, [tree, started] { kill_leftovers(tree, started); });
    apply();
}

void RunPanel::show_banner(const std::vector<runlog::Diagnosis>& ds) {
    static const std::map<std::string, const char*> kActionText = {
        {"check_memory", "Check memory"},           {"scratch", "Set a scratch folder\xE2\x80\xA6"},
        {"choose_root", "Choose the data folder\xE2\x80\xA6"}, {"open_data", "Open the Data tab"},
        {"build", "Build the programs\xE2\x80\xA6"}, {"start_over", "Tick Start over"}};
    if (ds.empty()) {
        banner_->hide();
        return;
    }
    QStringList parts;
    std::vector<std::pair<QString, std::function<void()>>> buttons;
    for (const auto& d : ds) {
        parts << "<b>" + qs(d.title) + ".</b> " + qs(d.advice);
        if (auto it = kActionText.find(d.action); it != kActionText.end())
            buttons.emplace_back(it->second, [this, action = d.action] {
                if (on_banner_action) on_banner_action(action);
            });
    }
    fill_banner(parts.join("<br>"), buttons, true);
}

void RunPanel::show_next(const QString& text, const std::vector<std::pair<QString, std::function<void()>>>& steps) { fill_banner(text, steps, false); }

void RunPanel::fill_banner(const QString& text, const std::vector<std::pair<QString, std::function<void()>>>& buttons, bool failure) {
    while (banner_buttons_->count()) {
        QLayoutItem* item = banner_buttons_->takeAt(0);
        if (item->widget()) item->widget()->deleteLater();
        delete item;
    }
    banner_->setStyleSheet(failure ? "QFrame#banner { background: rgba(198, 40, 40, 0.08); }" : "QFrame#banner { background: rgba(46, 125, 50, 0.08); }");
    banner_text_->setText(text);
    for (const auto& [name, act] : buttons) {
        auto* b = new QPushButton(name);
        connect(b, &QPushButton::clicked, this, [this, act = act] {
            act();
            banner_->hide();
        });
        banner_buttons_->addWidget(b);
    }
    auto* close = new QPushButton("Dismiss");
    connect(close, &QPushButton::clicked, banner_, &QWidget::hide);
    banner_buttons_->addStretch(1);
    banner_buttons_->addWidget(close);
    banner_->show();
}

std::string RunPanel::going(const std::string& run_folder) const {
    auto folder_of = [](const std::string& kind, const json::value& spec) -> std::string {
        if (!simjobs::sim_kind(kind) || !spec.is_object()) return "";
        try {
            return simjobs::from_dict(kind, spec.as_object())->run_folder();
        } catch (const std::exception&) {
            return "";
        }
    };
    // (the same folder in other words too: through a link, with '//')
    auto same = [&run_folder](const std::string& f) {
        std::error_code a, b;
        return !f.empty() && (f == run_folder || std::filesystem::weakly_canonical(f, a) == std::filesystem::weakly_canonical(run_folder, b)) && !a && !b;
    };
    if (run_folder.empty()) return "";
    if (running() && same(folder_of(last_job_.kind, last_job_.spec))) return "running";
    for (const auto& q : queue_)
        if (q->state == "waiting" && same(folder_of(q->kind, q->spec))) return "waiting";
    return "";
}

void RunPanel::notify(const std::string& title, const std::string& text) {
    if (const char* e = ::Env::value("LAMINA_GUI_NO_NOTIFY"); e && std::string(e) == "1") return;
    if (!q_notify_->isChecked()) return;
    const auto cmd = notify_command("Lamina: " + title, text);
    if (cmd.empty()) return;
    QStringList args;
    for (size_t k = 1; k < cmd.size(); k++) args << qs(cmd[k]);
    QProcess::startDetached(qs(cmd[0]), args);
}

// ---------------------------------------------------------------------------------------------------- the queue
namespace {
QColor state_color(const std::string& state) {
    if (state == "running") return QColor("#1565c0");
    if (state == "done") return QColor("#2e7d32");
    if (state == "failed") return QColor("#c62828");
    if (state == "stopped" || state == "skipped") return QColor("#b26a00");
    return QColor("gray");
}
}  // namespace

QWidget* RunPanel::build_queue_tab() {
    auto* w = new QWidget;
    auto* v = new QVBoxLayout(w);
    q_list_ = new QListWidget;
    connect(q_list_, &QListWidget::currentRowChanged, this, [this](int r) { show_queued(r); });
    v->addWidget(q_list_, 2);
    q_start_ = new QPushButton("Start queue");
    q_up_ = new QPushButton("Up");
    q_down_ = new QPushButton("Down");
    q_remove_ = new QPushButton("Remove");
    q_clear_ = new QPushButton("Clear finished");
    connect(q_start_, &QPushButton::clicked, this, [this] { start_queue(); });
    connect(q_up_, &QPushButton::clicked, this, [this] { move_queued(-1); });
    connect(q_down_, &QPushButton::clicked, this, [this] { move_queued(+1); });
    connect(q_remove_, &QPushButton::clicked, this, [this] { remove_queued(); });
    connect(q_clear_, &QPushButton::clicked, this, [this] { clear_finished(); });
    auto* row = new QHBoxLayout;
    for (auto* b : {q_start_, q_up_, q_down_, q_remove_, q_clear_}) row->addWidget(b);
    row->addStretch(1);
    v->addLayout(row);
    q_stop_on_fail_ = new QCheckBox("Stop the queue when a job fails (later jobs usually need its output)");
    q_wait_ = new QCheckBox("Before a grids, pipeline, custom-snapshot or simulation job, wait while another DTFE / PS-DTFE run is going");
    q_notify_ = new QCheckBox("Notify me when a job or the queue finishes (a desktop notification)");
    for (auto* cb : {q_stop_on_fail_, q_wait_, q_notify_}) {
        cb->setChecked(true);
        connect(cb, &QCheckBox::toggled, this, [this] { save_queue(); });
        v->addWidget(cb);
    }
    q_detail_ = new QPlainTextEdit;
    q_detail_->setReadOnly(true);
    q_detail_->setFont(mono());
    v->addWidget(q_detail_, 1);
    refresh_queue();
    return w;
}

void RunPanel::set_queue(std::vector<jobqueue::QueuedJob> q, bool stop_on_fail, bool wait, bool notify_on) {
    queue_.clear();
    for (auto& j : q) queue_.push_back(std::make_shared<jobqueue::QueuedJob>(std::move(j)));
    for (auto [cb, on] : {std::pair{q_stop_on_fail_, stop_on_fail}, {q_wait_, wait}, {q_notify_, notify_on}}) {
        cb->blockSignals(true);
        cb->setChecked(on);
        cb->blockSignals(false);
    }
    refresh_queue();
}

int RunPanel::queue_index(const QueuedPtr& q) const {
    for (size_t i = 0; i < queue_.size(); i++)
        if (queue_[i] == q) return int(i);
    return -1;
}

void RunPanel::save_queue() {
    if (!on_save_queue) return;
    json::array a;
    for (const auto& j : queue_) a.push_back(j->to_dict());
    on_save_queue(a, json::object{{"stop_on_fail", q_stop_on_fail_->isChecked()}, {"wait", q_wait_->isChecked()},
                                  {"notify", q_notify_->isChecked()}});
}

JobToRun RunPanel::job_to_run(const jobqueue::Built& b) const {
    JobToRun job;
    job.steps = b.steps();
    job.kind = b.kind();
    job.spec = b.to_dict();
    if (b.kind() == "grids") {
        const auto& r = static_cast<const jobs::RunSpec&>(*b.run_spec());
        job.grids_sim = r.sim;
        job.total_snaps = int64_t(r.snapshots.size());
        job.total_known = true;
        if (per_snap_estimate) job.per_snap_prior = per_snap_estimate(b);
    } else if (b.kind() == "pipeline") {
        // every simulation's snapshots, for the ETA: the script announces each one when it starts
        const auto& p = static_cast<const jobs::PipelineSpec&>(*b.run_spec());
        try {
            for (const auto& sim : p.sims)
                if (std::filesystem::is_directory(jobs::sim_dir(sim, p.data_root)))
                    job.total_snaps += int64_t(p.stale(sim).first.size());
            job.total_known = job.total_snaps > 0;
        } catch (const std::exception&) {
            job.total_snaps = 0;
        }
    }
    return job;
}

void RunPanel::enqueue(const jobqueue::Built& b) {
    auto q = std::make_shared<jobqueue::QueuedJob>(jobqueue::QueuedJob::of(b));
    queue_.push_back(q);
    save_queue();
    refresh_queue();
    q_list_->setCurrentRow(int(queue_.size()) - 1);
    results_->setCurrentWidget(queue_tab_);
    if (!proc_ && !run_ && !queue_running_) status_->setText(qs("Queued: " + q->title));
}

void RunPanel::start_queue() {
    if (queue_running_ || !jobqueue::next_waiting([this] {
            std::vector<jobqueue::QueuedJob> v;
            for (const auto& j : queue_) v.push_back(*j);
            return v;
        }()))
        return;
    queue_running_ = true;
    if (!proc_ && !run_) log_->clear();
    next_queued();
    queue_buttons();
}

void RunPanel::next_queued() {
    if (!queue_running_ || proc_ || run_) return;      // paused, or a job is running (its end calls this again)
    QueuedPtr q;
    for (const auto& j : queue_)
        if (j->state == "waiting") {
            q = j;
            break;
        }
    if (!q) {
        queue_running_ = false;
        std::vector<jobqueue::QueuedJob> v;
        for (const auto& j : queue_) v.push_back(*j);
        const std::string counts = jobqueue::state_counts(v);
        status_->setText(qs("Queue finished: " + counts));
        notify("Queue finished", counts);
        refresh_queue();
        return;
    }
    std::optional<jobqueue::Built> b;
    try {
        b = q->build();
    } catch (const std::exception& e) {
        skip_queued(q, std::string("unreadable settings: ") + e.what(), true);
        return;
    }
    if (jobqueue::heavy_kind(q->kind) && q_wait_->isChecked()) {
        const machine::Processes procs = machine::dtfe_processes(0.0);
        if (!procs.runs.empty()) {
            const auto& r = procs.runs.front();
            std::string eta;
            if (wait_eta)
                if (auto e = wait_eta(r.pid); e && *e >= 0) eta = ", ETA " + runlog::format_duration(*e);
            status_->setText(qs("Queue: waiting for " + r.name + " (pid " + std::to_string(r.pid) + eta +
                                ") to finish before '" + q->title + "'"));
            QTimer::singleShot(wait_poll_ms, this, [this] { next_queued(); });
            return;
        }
    }
    const std::vector<jobs::Step> steps = b->steps();
    std::string error;
    for (const auto& [lv, m] : b->problems())
        if (lv == "error") {
            error = m;
            break;
        }
    if (steps.empty()) {
        skip_queued(q, "nothing left to do", false);
        return;
    }
    if (!error.empty()) {
        skip_queued(q, error, true);
        return;
    }
    q->state = "running";
    q->note.clear();
    save_queue();
    refresh_queue();
    JobToRun job = job_to_run(*b);
    job.steps = steps;
    start(std::move(job), q);
}

void RunPanel::skip_queued(const QueuedPtr& q, const std::string& why, bool failed) {
    q->state = failed ? "skipped" : "done";
    q->note = why;
    log_->appendPlainText(qs(std::string(failed ? "Skipped" : "Nothing to do for") + " '" + q->title + "': " + why));
    save_queue();
    refresh_queue();
    if (failed && q_stop_on_fail_->isChecked()) {
        queue_running_ = false;
        status_->setText(qs("Queue stopped: '" + q->title + "' could not start (" + why + ")"));
        queue_buttons();
        return;
    }
    QTimer::singleShot(0, this, [this] { next_queued(); });
}

void RunPanel::refresh_queue() {
    const int row = q_list_->currentRow();
    q_list_->blockSignals(true);
    q_list_->clear();
    for (size_t k = 0; k < queue_.size(); k++) {
        const auto& j = *queue_[k];
        auto* it = new QListWidgetItem(qs(jobqueue::queue_line(j, k + 1)));
        it->setForeground(state_color(j.state));
        it->setToolTip(qs(jobqueue::queue_tip(j)));
        q_list_->addItem(it);
    }
    q_list_->blockSignals(false);
    if (!queue_.empty()) q_list_->setCurrentRow(std::min(std::max(row, 0), int(queue_.size()) - 1));
    show_queued(q_list_->currentRow());
    int waiting = 0;
    for (const auto& j : queue_) waiting += j->state == "waiting";
    results_->setTabText(results_->indexOf(queue_tab_),
                         waiting ? QString("Queue (%1 waiting)").arg(waiting) : QString("Queue"));
    queue_buttons();
}

void RunPanel::queue_buttons() {
    const int row = q_list_->currentRow();
    const QueuedPtr sel = row >= 0 && row < int(queue_.size()) ? queue_[size_t(row)] : nullptr;
    const bool editable = sel && sel != current_job_;
    bool waiting = false, other = false, finished = false;
    for (const auto& j : queue_) {
        waiting |= j->state == "waiting";
        other |= j->state != "waiting";
        finished |= j->state != "waiting" && j->state != "running";
    }
    q_start_->setEnabled(!queue_running_ && waiting);
    q_start_->setText(other && waiting ? "Resume queue" : "Start queue");
    q_up_->setEnabled(editable && row > 0);
    q_down_->setEnabled(editable && row < int(queue_.size()) - 1);
    q_remove_->setEnabled(editable);
    q_clear_->setEnabled(finished);
}

void RunPanel::show_queued(int row) {
    if (row < 0 || row >= int(queue_.size())) {
        q_detail_->setPlainText("Queue jobs from any tab with 'Add to queue'.");
        queue_buttons();
        return;
    }
    q_detail_->setPlainText(qs(jobqueue::queue_detail(*queue_[size_t(row)])));
    queue_buttons();
}

void RunPanel::move_queued(int delta) {
    const int row = q_list_->currentRow(), to = row + delta;
    if (row < 0 || row >= int(queue_.size()) || to < 0 || to >= int(queue_.size())) return;
    std::swap(queue_[size_t(row)], queue_[size_t(to)]);
    save_queue();
    refresh_queue();
    q_list_->setCurrentRow(to);
}

void RunPanel::remove_queued() {
    const int row = q_list_->currentRow();
    if (row >= 0 && row < int(queue_.size()) && queue_[size_t(row)] != current_job_) {
        queue_.erase(queue_.begin() + row);
        save_queue();
        refresh_queue();
    }
}

void RunPanel::clear_finished() {
    std::vector<QueuedPtr> keep;
    for (const auto& j : queue_)
        if (j->state == "waiting" || j->state == "running") keep.push_back(j);
    queue_ = std::move(keep);
    save_queue();
    refresh_queue();
}

}  // namespace lamina::app
