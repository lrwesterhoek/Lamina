// The run panel (see run_panel.h).
#include "run_panel.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#include <QApplication>
#include <QCheckBox>
#include <QElapsedTimer>
#include <QListWidgetItem>
#include <QClipboard>
#include <QDesktopServices>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPointer>
#include <QProcess>
#include <QProcessEnvironment>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollBar>
#include <QTabWidget>
#include <QTextCursor>
#include <QTextBlock>
#include <QTextDocument>
#include <QTextDocumentFragment>
#include <QThread>
#include <QTimer>
#include <QToolButton>
#include <QUrl>
#include <QVBoxLayout>

#include "../analysis/base/free_later.h"
#include "../analysis/runs/machine.h"
#include "../analysis/base/proc.h"
#include "../analysis/runs/runlog.h"
#include "../env_knobs.h"
#include "app_style.h"
#include "text.h"
#include "view_line.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

namespace {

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

// a step's processes, asked to end (deepest first), and when each started
struct Ended {
    std::vector<int64_t> pids;
    std::optional<std::map<int64_t, std::string>> started;
};
Ended end_tree(int64_t pid) {
    Ended t{process_tree(pid), {}};
    for (auto it = t.pids.rbegin(); it != t.pids.rend(); ++it) ::kill(static_cast<pid_t>(*it), SIGTERM);
    t.started = start_times(t.pids);
    return t;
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
    // the exact commands a run executes: hidden unless asked for (View > Show commands)
    cmd_box_ = new QWidget;
    auto* cb = new QVBoxLayout(cmd_box_);
    cb->setContentsMargins(0, 0, 0, 0);
    auto* head = beside();
    cmd_title_ = new QLabel("");
    cmd_title_->setFont(AppStyle::title_font());
    cmd_title_->setIndent(sizes::kTitleIn);
    cmd_title_->setMinimumHeight(ViewLine::first_height(fontMetrics()));      // (beside the tab bar)
    head->addWidget(cmd_title_, 1);
    copy_btn_ = new QPushButton("Copy");
    connect(copy_btn_, &QPushButton::clicked, this, [this] { if (on_copy_commands) on_copy_commands(); });
    head->addWidget(copy_btn_);
    export_btn_ = new QPushButton(QString::fromUtf8("Export\u2026"));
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
    cmd_view_->setFont(mono());
    cmd_view_->setMaximumHeight(130);
    cb->addWidget(cmd_view_);
    cmd_box_->setVisible(false);
    v->addWidget(cmd_box_);

    auto* checks = new QLabel("Checks");
    checks->setFont(AppStyle::title_font());
    checks->setIndent(sizes::kTitleIn);
    checks->setMinimumHeight(ViewLine::first_height(fontMetrics()) + sizes::kInside - sizes::kRow);      // (beside the tab bar)
    checks->setAlignment(Qt::AlignVCenter | Qt::AlignLeft);
    checks->setContentsMargins(0, 0, 0, sizes::kInside - sizes::kRow);
    v->addWidget(checks);
    checks_ = new CheckList;
    checks_->setMaximumHeight(110);
    checks_->setWordWrap(true);
    v->addWidget(checks_);
    estimate_ = note();
    v->addWidget(estimate_);

    auto* buttons = beside();
    run_btn_ = new QPushButton("Run");
    run_btn_->setDefault(true);
    queue_btn_ = new QPushButton("Add to queue");
    mem_btn_ = new QPushButton("Check memory");
    mem_btn_->setToolTip("Predicts each snapshot's memory without running it");
    stop_btn_ = new QPushButton("Stop");
    stop_btn_->setEnabled(false);
    status_ = new QLabel("Idle");
    status_->setMinimumWidth(1);                                                      // (a long job's name does not widen the window)
    for (auto* b : {run_btn_, queue_btn_, mem_btn_, stop_btn_}) buttons->addWidget(b);
    buttons->addWidget(status_, 1);
    v->addLayout(buttons);
    connect(run_btn_, &QPushButton::clicked, this, [this] { if (on_run) on_run(); });
    connect(queue_btn_, &QPushButton::clicked, this, [this] { if (on_enqueue) on_enqueue(); });
    connect(mem_btn_, &QPushButton::clicked, this, [this] { if (on_check_memory) on_check_memory(); });
    connect(stop_btn_, &QPushButton::clicked, this, [this] { stop_shown(); });
    connect(status_, &QLabel::linkActivated, this, [this] { next_problem(true); });

    auto* prog = beside();
    snap_label_ = new QLabel("");
    bar_ = new QProgressBar;
    bar_->setRange(0, 1);
    bar_->setValue(0);
    bar_->setFormat("");
    count_ = new QLabel("");
    clock_ = new QLabel("");
    clock_->setStyleSheet("color: gray");
    clock_timer_ = new QTimer(this);
    clock_timer_->setInterval(1000);
    connect(clock_timer_, &QTimer::timeout, this, [this] {
        if (!run_) return;
        run_->tick();
        show_words();
        if (on_progress) on_progress();
    });
    prog->addWidget(snap_label_);
    prog->addWidget(bar_, 1);
    prog->addWidget(count_);
    prog->addWidget(clock_);
    v->addLayout(prog);
    show_words();

    const auto banner = [v](const char* colour) {
        Banner b{new QFrame, new QLabel, beside()};
        b.frame->setObjectName("banner");       // (its colour for itself only: a label is a QFrame too)
        b.frame->setStyleSheet(QString("QFrame#banner { background: rgba(%1, 0.10); border: 1px solid rgba(%1, 0.35); border-radius: %2px; }")
                                   .arg(colour).arg(sizes::kBoxRound));
        auto* bl = new QVBoxLayout(b.frame);
        b.text->setWordWrap(true);
        b.text->setTextInteractionFlags(Qt::TextSelectableByMouse);
        bl->addWidget(b.text);
        bl->addLayout(b.buttons);
        b.frame->hide();
        v->addWidget(b.frame);
        return b;
    };
    failure_ = banner("198, 40, 40");
    next_ = banner("46, 125, 50");

    results_ = new QTabWidget;
    log_ = new QPlainTextEdit;
    log_->setReadOnly(true);
    log_->setFont(mono());
    log_->setMaximumBlockCount(20000);
    follow_end(log_);
    log_page_ = new QWidget;
    auto* page = new QVBoxLayout(log_page_);
    page->addLayout(build_log_buttons());
    page->addWidget(log_, 1);
    results_->addTab(log_page_, "Log");
    queue_tab_ = build_queue_tab();
    results_->addTab(queue_tab_, "Queue");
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
    if (!proc_) return;
    proc_->disconnect();
    const Ended t = end_tree(proc_->processId());
    proc_->waitForFinished(2000);
    kill_leftovers(t.pids, t.started);
}

QLayout* RunPanel::build_log_buttons() {
    auto* h = beside();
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
                       B{"Next problem", "", [this] { next_problem(); }}}) {
        auto* t = new QToolButton;
        t->setText(b.text);
        t->setToolTip(b.tip);
        connect(t, &QToolButton::clicked, this, b.fn);
        h->addWidget(t);
    }
    find_count_ = new QLabel("");
    find_count_->setStyleSheet("color: gray");
    h->addWidget(find_count_);
    auto* copy = new QToolButton;
    copy->setText("Copy log");
    connect(copy, &QToolButton::clicked, this, [this] { copy_log(); });
    open_log_ = new QToolButton;
    open_log_->setText("Open log");
    connect(open_log_, &QToolButton::clicked, this, [this] { QDesktopServices::openUrl(QUrl::fromLocalFile(qs(last_log_path_))); });
    h->addStretch(1);
    h->addWidget(copy);
    h->addWidget(open_log_);
    log_file_changed();
    return h;
}

void RunPanel::copy_log() {
    QApplication::clipboard()->setText(log_->toPlainText());
    if (on_message) on_message("Log copied");
}

void RunPanel::show_log() { results_->setCurrentWidget(log_page_); }

void RunPanel::log_file_changed() {
    if (last_log_path_.empty()) return open_log_->setEnabled(false);
    looks_.ask("log", [this, path = last_log_path_] {
        std::error_code ec;
        return [this, there = std::filesystem::is_regular_file(path, ec)] { open_log_->setEnabled(there); };
    });
}

bool RunPanel::find_in_log(const QString& text, bool back) {
    if (text.isEmpty()) return false;
    show_log();
    const QRegularExpression re(QRegularExpression::escape(text), QRegularExpression::CaseInsensitiveOption);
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

bool RunPanel::next_problem(bool first) {
    show_log();
    std::vector<int> lines;
    for (QTextBlock b = log_->document()->begin(); b.isValid(); b = b.next())
        if (jobrun::problem_line(b.text().toStdString())) lines.push_back(b.blockNumber());
    if (lines.empty()) {
        find_count_->setText("none");
        return false;
    }
    const QTextCursor at = log_->textCursor();
    const int from = first ? job_log_.blockNumber() : at.blockNumber() + (at.hasSelection() ? 1 : 0);
    auto it = std::lower_bound(lines.begin(), lines.end(), from);
    if (it == lines.end()) it = lines.begin();
    QTextCursor c(log_->document()->findBlockByNumber(*it));
    c.movePosition(QTextCursor::EndOfBlock, QTextCursor::KeepAnchor);
    log_->setTextCursor(c);
    log_->centerCursor();
    find_count_->setText(QString("%1 of %2").arg(it - lines.begin() + 1).arg(lines.size()));
    return true;
}

QString RunPanel::status_text() const {
    const QString t = status_->text();
    return Qt::mightBeRichText(t) ? QTextDocumentFragment::fromHtml(t).toPlainText() : t;
}

// beside the bar; without any it is as wide as the rest
void RunPanel::show_words() {
    snap_label_->setText(run_ ? qs(run_->panel().snap_label) : QString());
    clock_->setText(run_ ? qs(run_->panel().clock) : QString());
    count_->setText(run_ ? bar_->text() : QString());                                 // ('chunks 24/64')
    for (QLabel* l : {snap_label_, count_, clock_}) l->setVisible(!l->text().isEmpty());
}

void RunPanel::apply() {
    if (!run_) return;
    const auto& p = run_->panel();
    status_->setText(qs(p.status));
    show_words();
    const bool busy = running();
    run_btn_->setEnabled(!busy);
    stop_btn_->setEnabled(busy);
    if (on_progress) on_progress();
}

bool RunPanel::start(JobToRun job, QueuedPtr qjob) {
    if (running() || job.steps.empty()) return false;
    run_ = std::make_unique<jobrun::Run>(std::move(job.steps), job.grids_sim, job.total_snaps, job.total_known,
                                         job.per_snap_prior);
    run_->append_log = [this](const std::string& t) { log_->appendPlainText(qs(t)); };
    run_->log_path_changed = [this] {
        last_log_path_ = run_->last_log_path();
        log_file_changed();
    };
    run_->bar_range = [this](int64_t lo, int64_t hi) { bar_->setRange(int(lo), int(hi)); };
    run_->bar_value = [this](int64_t v) { bar_->setValue(int(v)); };
    run_->bar_format = [this](const std::string& f) { bar_->setFormat(qs(f)); };
    next_.frame->hide();
    if (failed_.size() && !failed_.front().earlier) {        // (the box stays, and says whose it is)
        for (auto& f : failed_) f.earlier = true;
        fill_failures();
    }
    current_job_ = qjob;
    title_ = qjob ? qjob->title : !job.title.empty() ? job.title : run_->steps()[0].label;
    if (!job.kind.empty()) {
        last_job_ = job;
        last_job_.steps.clear();
    }
    queue_timer_->stop();
    if (!qjob) {
        log_->clear();
    } else {
        const std::string rule(72, '=');
        log_->appendPlainText(QString(log_->document()->blockCount() > 1 ? "\n" : "") + qs(rule) + "\n" + qs(qjob->title) + "\n" + qs(rule));
    }
    job_log_ = QTextCursor(log_->document());
    job_log_.movePosition(QTextCursor::End);
    job_log_.setKeepPositionOnInsert(true);
    show_log();
    run_->begin();
    clock_timer_->start();
    apply();
    if (on_state) on_state();
    if (!freeing()) {
        next_step();
        return true;
    }
    // (the run plans by the memory that is free: what Explore has just let go of is given back first)
    when_freed([self = QPointer<RunPanel>(this)] {
        QMetaObject::invokeMethod(qApp, [self] {
            if (self && self->run_ && !self->proc_) self->next_step();
        }, Qt::QueuedConnection);
    });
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
    if (st.splits_log()) env.insert("LAMINA_SPLIT_LOG", "1");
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
    log_file_changed();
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
                     (problems ? ", " + std::to_string(problems) + " problem line" + (problems > 1 ? "s" : "") : "") +
                     (f.took.empty() ? "" : ", took " + f.took);
        save_queue();
        refresh_queue();
    }
    const bool failed = !stopping && f.ok < f.steps;
    if (waiting() && !paused_ && (stopping || (failed && q_stop_on_fail_->isChecked()))) {
        pause_queue(false);
        status_->setText(stopping ? "Stopped; the queue is paused" : qs("Queue paused: '" + title_ + "' failed"));
        if (failed) notify("Queue paused", "'" + title_ + "' failed after " + f.took);
    } else {
        const bool goes_on = waiting() && !paused_;
        if (!f.notify_title.empty() && (!queue_running_ || (!goes_on && ran_.size() < 2))) notify(f.notify_title, title_ + f.notify_text);
        if (goes_on) {
            if (!queue_running_) ran_.clear();
            queue_running_ = true;
            queue_timer_->start(0);
        } else if (queue_running_) {
            queue_ended("");
        }
    }
    if (problems && status_->text() == qs(status))
        status_->setText("<a href=\"problem\">" + qs(status).toHtmlEscaped() + "</a>");
    run_btn_->setEnabled(true);
    stop_btn_->setEnabled(false);
    queue_buttons();
    if (on_finished) on_finished(f);
    if (on_state) on_state();
}

void RunPanel::stop() {
    if (!proc_ || !run_) {
        if (run_) run_->stop();                              // (its first program is about to start)
        else if (queue_running_) pause_queue(false);         // (waiting for another run)
        return;
    }
    run_->stop();
    apply();
    // in a thread: which processes there are takes a program of its own to say. After a grace period every process of the
    // run that is still there is forced to end (a pid reused meanwhile is not ours)
    std::thread([pid = int64_t(proc_->processId())] {
        const Ended t = end_tree(pid);
        std::this_thread::sleep_for(std::chrono::seconds(5));
        kill_leftovers(t.pids, t.started);
    }).detach();
}

void RunPanel::stop_shown() {
    if (!on_stop_check || !on_stop_check()) stop();
}

void RunPanel::stop_now() {
    if (run_) {
        run_->stop();
        const Ended t = proc_ ? end_tree(proc_->processId()) : Ended{};
        apply();
        auto wait = [this, &t](int ms) {
            auto going = [this, &t] {
                return running() || std::any_of(t.pids.begin(), t.pids.end(), [](int64_t pid) { return ::kill(static_cast<pid_t>(pid), 0) == 0; });
            };
            QElapsedTimer clock;
            clock.start();
            while (going() && clock.elapsed() < ms) {
                QApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
                QThread::msleep(10);
            }
        };
        wait(5000);
        kill_leftovers(t.pids, t.started);
        wait(2000);
    }
    queue_timer_->stop();
    queue_running_ = false;
}

void RunPanel::show_banner(const std::vector<runlog::Diagnosis>& ds) {
    if (ds.empty()) return;
    QStringList parts;
    Failure f{title_, last_job_.kind, {}, {}};
    for (const auto& d : ds) {
        parts << "<b>" + qs(d.title) + ".</b> " + qs(d.advice);
        f.actions.push_back(d.action);
    }
    f.text = parts.join("<br>");
    failed_.insert(failed_.begin(), f);
    fill_failures();
}

void RunPanel::show_failure(const QString& text) {
    failed_.insert(failed_.begin(), Failure{"", "", text, {}});
    fill_failures();
}

// the red box: the failed jobs since it was closed, the newest first
void RunPanel::fill_failures() {
    static const std::map<std::string, const char*> kActionText = {
        {"check_memory", "Check memory"},           {"scratch", "Set a scratch folder\xE2\x80\xA6"},
        {"choose_root", "Choose the data folder\xE2\x80\xA6"}, {"open_data", "Open the Data tab"},
        {"build", "Build the programs\xE2\x80\xA6"}, {"start_over", "Tick Make everything again"}};
    constexpr size_t kShown = 3;
    QStringList parts;
    Buttons buttons;
    std::set<std::string> have;
    for (size_t k = 0; k < std::min(kShown, failed_.size()); k++) {
        const Failure& f = failed_[k];
        QString text = f.text;
        if (f.earlier) text.replace("See the end of the log", "See its last lines in the log");      // (another job's are the end)
        parts << (f.title.empty() || (!f.earlier && failed_.size() == 1) ? "" : qs(f.title).toHtmlEscaped() + ": ") + text;
        for (const auto& action : f.actions)
            if (const auto it = kActionText.find(action); it != kActionText.end() && have.insert(action).second)
                buttons.emplace_back(it->second, [this, kind = f.kind, action] {
                    std::erase_if(failed_, [&](const Failure& x) { return x.kind == kind && std::count(x.actions.begin(), x.actions.end(), action); });
                    if (!failed_.empty()) fill_failures();                  // (another job's stays until it is closed)
                    if (on_banner_action) on_banner_action(kind, action);
                });
    }
    if (failed_.size() > kShown) parts << QString("%1 more failed").arg(failed_.size() - kShown);
    fill_banner(failure_, parts.join("<br>"), buttons, [this] { failed_.clear(); });
}

QString RunPanel::text_of(const Banner& b) const { return b.frame->isVisibleTo(this) ? b.text->text() : QString(); }

void RunPanel::show_next(const QString& text, const Buttons& steps) { fill_banner(next_, text, steps); }

void RunPanel::fill_banner(const Banner& b, const QString& text, const Buttons& buttons, const std::function<void()>& on_close) {
    while (b.buttons->count()) {
        QLayoutItem* item = b.buttons->takeAt(0);
        if (item->widget()) item->widget()->hide(), item->widget()->deleteLater();
        delete item;
    }
    b.text->setText(text);
    for (const auto& [name, act] : buttons) {
        auto* button = new QPushButton(name);
        connect(button, &QPushButton::clicked, this, [act = act, frame = b.frame] {
            frame->hide();
            act();
        });
        b.buttons->addWidget(button);
    }
    auto* dismiss = new QPushButton("Dismiss");
    connect(dismiss, &QPushButton::clicked, this, [frame = b.frame, on_close] {
        if (on_close) on_close();
        frame->hide();
    });
    b.buttons->addStretch(1);
    b.buttons->addWidget(dismiss);
    b.frame->show();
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
    if (!notify_) return;
    const auto cmd = notify_command("Lamina: " + title, text);
    if (cmd.empty()) return;
    QStringList args;
    for (size_t k = 1; k < cmd.size(); k++) args << qs(cmd[k]);
    QProcess::startDetached(qs(cmd[0]), args);
}

// ---------------------------------------------------------------------------------------------------- the queue
namespace {
QColor state_color(const std::string& state) {
    if (state == "running") return QColor(colours::kGoing);
    if (state == "done") return QColor(colours::kDone);
    if (state == "failed") return QColor(colours::kWrong);
    if (state == "stopped" || state == "skipped") return QColor(colours::kLookOut);
    return QColor("gray");
}
}  // namespace

QWidget* RunPanel::build_queue_tab() {
    auto* w = new QWidget;
    auto* v = new QVBoxLayout(w);
    q_list_ = new QListWidget;
    q_list_->setItemDelegate(new SignRows(q_list_));
    connect(q_list_, &QListWidget::currentRowChanged, this, [this](int r) { show_queued(r); });
    v->addWidget(q_list_, 2);
    queue_timer_ = new QTimer(this);
    queue_timer_->setSingleShot(true);
    connect(queue_timer_, &QTimer::timeout, this, [this] { next_queued(); });
    q_pause_ = new QPushButton("Pause queue");
    q_up_ = new QPushButton("Up");
    q_down_ = new QPushButton("Down");
    q_again_ = new QPushButton("Run again");
    q_remove_ = new QPushButton("Remove");
    q_clear_ = new QPushButton("Clear finished");
    connect(q_pause_, &QPushButton::clicked, this, [this] { paused_ ? resume_queue() : pause_queue(); });
    connect(q_up_, &QPushButton::clicked, this, [this] { move_queued(-1); });
    connect(q_down_, &QPushButton::clicked, this, [this] { move_queued(+1); });
    connect(q_again_, &QPushButton::clicked, this, [this] { run_again(); });
    connect(q_remove_, &QPushButton::clicked, this, [this] { remove_queued(); });
    connect(q_clear_, &QPushButton::clicked, this, [this] { clear_finished(); });
    auto* row = new WrapRow;
    for (auto* b : {q_pause_, q_up_, q_down_, q_again_, q_remove_, q_clear_}) row->addWidget(b);
    v->addLayout(row);
    q_stop_on_fail_ = new QCheckBox("Pause when a job fails");
    q_wait_ = new QCheckBox("Wait for other runs on this computer");
    for (auto* cb : {q_stop_on_fail_, q_wait_}) {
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
    notify_ = notify_on;
    for (auto [cb, on] : {std::pair{q_stop_on_fail_, stop_on_fail}, {q_wait_, wait}}) {
        cb->blockSignals(true);
        cb->setChecked(on);
        cb->blockSignals(false);
    }
    if (waiting()) pause_queue(false);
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
                                  {"notify", notify_}});
}

JobToRun RunPanel::job_to_run(const jobqueue::Built& b) {
    JobToRun job;
    job.steps = b.steps();
    job.kind = b.kind();
    job.spec = b.to_dict();
    job.title = b.summary();
    if (b.kind() == "grids") {
        const auto& r = static_cast<const jobs::RunSpec&>(*b.run_spec());
        job.grids_sim = r.sim;
        job.total_snaps = int64_t(r.snapshots.size());
        job.total_known = true;
    } else if (b.kind() == "pipeline") {
        // every simulation's snapshots, for the ETA: the script announces each one when it starts
        const auto& p = static_cast<const jobs::PipelineSpec&>(*b.run_spec());
        try {
            bool known = true;
            for (const auto& sim : p.sims)
                if (std::filesystem::is_directory(jobs::sim_dir(sim, p.data_root))) {
                    const auto c = p.to_compute(sim);
                    known = known && c.unsure.empty();
                    job.total_snaps += int64_t(c.todo.size());
                }
            if (!known) job.total_snaps = 0;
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
    if (paused_ && !running()) say_paused();
    next_queued();
}

int RunPanel::waiting() const {
    return int(std::count_if(queue_.begin(), queue_.end(), [](const QueuedPtr& j) { return j->state == "waiting"; }));
}

void RunPanel::say_paused() {
    const int n = waiting();
    status_->setText("Queue paused" + (n ? QString(": %1 job%2 waiting").arg(n).arg(n == 1 ? "" : "s") : QString()));
}

void RunPanel::pause_queue(bool chosen) {
    paused_ = true;
    pause_chosen_ = chosen;
    queue_running_ = false;
    queue_timer_->stop();
    refresh_queue();
    if (running()) return;
    say_paused();
    if (on_state) on_state();
}

void RunPanel::resume_queue() {
    paused_ = false;
    queue_running_ = static_cast<bool>(current_job_);
    refresh_queue();
    if (!running()) status_->setText("Idle");
    next_queued();
}

void RunPanel::queue_ended(const std::string& single) {
    queue_running_ = false;
    if (ran_.size() > 1) {
        std::vector<jobqueue::QueuedJob> v;
        for (const auto& j : ran_) v.push_back(*j);
        const std::string counts = jobqueue::state_counts(v);
        status_->setText(qs("Queue finished: " + counts));
        notify("Queue finished", counts);
    } else if (!single.empty()) {
        status_->setText(qs(single));
    }
    refresh_queue();
    if (on_state) on_state();
}

struct RunPanel::Turn {
    std::string skip;                                  // why it is left out ('': it is not)
    bool failed = false;                               // ... as one that could not start
    std::optional<machine::Process> busy;              // the run on this computer that it waits for
    bool counting = false;                             // the snapshots it will compute are still being counted
    JobToRun job;
};

void RunPanel::next_queued() {
    if (paused_ || running()) return;                  // (the end of the job that runs calls this again)
    const auto first = std::find_if(queue_.begin(), queue_.end(), [](const QueuedPtr& j) { return j->state == "waiting"; });
    if (first == queue_.end()) {
        if (queue_running_) queue_ended("");
        return;
    }
    const QueuedPtr q = *first;
    if (!queue_running_) {
        queue_running_ = true;
        ran_.clear();
        log_->clear();
        if (on_state) on_state();
    }
    looks_.ask("next", [this, q, queued = *q, wait = q_wait_->isChecked()] {
        const auto t = std::make_shared<Turn>();
        try {
            const jobqueue::Built b = queued.build();
            if (wait && jobqueue::heavy_kind(queued.kind))
                if (const machine::Processes procs = machine::dtfe_processes(0.0); const machine::Process* p = procs.busy()) t->busy = *p;
            if (!t->busy) t->counting = b.kind() == "pipeline" && static_cast<const jobs::PipelineSpec&>(*b.run_spec()).counting();
            if (!t->busy && !t->counting) {
                t->job = job_to_run(b);
                const jobs::Problems problems = b.problems();
                const auto stops = std::find_if(problems.begin(), problems.end(), [](const auto& p) { return jobs::stops(p); });
                if (t->job.steps.empty()) t->skip = "nothing left to do";
                else if (stops != problems.end()) t->skip = stops->second, t->failed = true;
            }
        } catch (const std::exception& e) {
            t->skip = std::string("unreadable settings: ") + e.what(), t->failed = true;
        }
        return [this, q, t] { take_turn(q, *t); };
    });
}

void RunPanel::take_turn(const QueuedPtr& q, const Turn& t) {
    if (paused_ || running()) return;
    const auto first = std::find_if(queue_.begin(), queue_.end(), [](const QueuedPtr& j) { return j->state == "waiting"; });
    if (first == queue_.end() || *first != q) return next_queued();        // (moved or removed meanwhile)
    if (!t.skip.empty()) return skip_queued(q, t.skip, t.failed);
    if (t.busy) {
        std::string left;
        if (wait_eta)
            if (auto e = wait_eta(t.busy->pid); e && *e >= 0) left = ", ~" + times::duration(*e) + " left";
        status_->setText(qs("Waiting for " + t.busy->name + " (pid " + std::to_string(t.busy->pid) + ")" + left));
        queue_timer_->start(wait_poll_ms);
        return;
    }
    if (t.counting) {
        status_->setText(qs("Counting the snapshots of '" + q->title + "'…"));
        queue_timer_->start(100);
        return;
    }
    ran_.push_back(q);
    q->state = "running";
    q->note.clear();
    save_queue();
    refresh_queue();
    start(t.job, q);
}

void RunPanel::skip_queued(const QueuedPtr& q, const std::string& why, bool failed) {
    q->state = failed ? "skipped" : "done";
    q->note = why;
    ran_.push_back(q);
    const std::string said = failed ? "'" + q->title + "' could not start: " + why : "Nothing to do for '" + q->title + "'";
    log_->appendPlainText(qs(said));
    save_queue();
    refresh_queue();
    if (!waiting()) {
        queue_ended(said);
    } else if (failed && q_stop_on_fail_->isChecked()) {
        pause_queue(false);
        status_->setText(qs("Queue paused: " + said));
        notify("Queue paused", said);
    } else {
        queue_timer_->start(0);
    }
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
    const int n = waiting();
    results_->setTabText(results_->indexOf(queue_tab_), (n ? QString("Queue (%1 waiting").arg(n) + (paused_ ? ", paused)" : ")")
                                                           : QString(paused_ ? "Queue (paused)" : "Queue")));
    queue_buttons();
}

void RunPanel::queue_buttons() {
    const int row = q_list_->currentRow();
    const QueuedPtr sel = row >= 0 && row < int(queue_.size()) ? queue_[size_t(row)] : nullptr;
    const bool editable = sel && sel != current_job_;
    const bool finished = std::any_of(queue_.begin(), queue_.end(), [](const QueuedPtr& j) { return j->state != "waiting" && j->state != "running"; });
    q_pause_->setText(paused_ ? "Resume queue" : "Pause queue");
    q_up_->setEnabled(editable && row > 0);
    q_down_->setEnabled(editable && row < int(queue_.size()) - 1);
    q_again_->setEnabled(editable && (sel->state == "failed" || sel->state == "stopped" || sel->state == "skipped"));
    q_remove_->setEnabled(editable);
    q_clear_->setEnabled(finished);
}

void RunPanel::show_queued(int row) {
    if (row < 0 || row >= int(queue_.size())) {
        looks_.drop("detail");
        q_detail_->setPlainText(queue_.empty() ? "The queue is empty" : "");
        queue_buttons();
        return;
    }
    std::vector<std::pair<std::string, json::value>> earlier;      // the jobs that run before it, whose output it will find
    for (int i = 0; i < row; i++)
        if (const auto& j = queue_[size_t(i)]; j->state == "waiting" || j->state == "running") earlier.emplace_back(j->kind, j->spec);
    looks_.ask("detail", [this, queued = *queue_[size_t(row)], earlier] {
        std::vector<jobs::Coming> before;
        for (const auto& e : earlier)
            for (auto& c : jobqueue::will_make(e.first, e.second)) before.push_back(std::move(c));
        return [this, text = qs(jobqueue::queue_detail(queued, before))] {
            if (text != q_detail_->toPlainText()) q_detail_->setPlainText(text);
        };
    });
    queue_buttons();
}

void RunPanel::counted() {
    const int row = q_list_->currentRow();
    if (row >= 0 && row < int(queue_.size()) && queue_[size_t(row)]->kind == "pipeline") show_queued(row);
}

void RunPanel::move_queued(int delta) {
    const int row = q_list_->currentRow(), to = row + delta;
    if (row < 0 || row >= int(queue_.size()) || to < 0 || to >= int(queue_.size())) return;
    std::swap(queue_[size_t(row)], queue_[size_t(to)]);
    save_queue();
    refresh_queue();
    q_list_->setCurrentRow(to);
}

void RunPanel::run_again() {
    const int row = q_list_->currentRow();
    if (row < 0 || row >= int(queue_.size()) || queue_[size_t(row)] == current_job_) return;
    const QueuedPtr q = queue_[size_t(row)];
    q->state = "waiting";
    q->note.clear();
    std::erase(ran_, q);
    save_queue();
    refresh_queue();
    if (paused_ && !running()) say_paused();
    next_queued();
}

void RunPanel::remove_queued() {
    const int row = q_list_->currentRow();
    if (row >= 0 && row < int(queue_.size()) && queue_[size_t(row)] != current_job_) {
        queue_.erase(queue_.begin() + row);
        jobs_removed();
    }
}

void RunPanel::clear_finished() {
    std::vector<QueuedPtr> keep;
    for (const auto& j : queue_)
        if (j->state == "waiting" || j->state == "running") keep.push_back(j);
    queue_ = std::move(keep);
    jobs_removed();
}

void RunPanel::jobs_removed() {
    const bool over = paused_ && !pause_chosen_ && !waiting();
    if (over) paused_ = false;
    save_queue();
    refresh_queue();
    if (paused_ && !running()) {
        say_paused();
    } else if (!running() && (over || (queue_running_ && !waiting()))) {
        status_->setText("Idle");
        next_queued();
    }
    if (over && on_state) on_state();
}

}  // namespace lamina::app
