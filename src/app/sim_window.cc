// The simulation windows' common part (sim_window.h).
#include "sim_window.h"

#include <algorithm>

#include <QEvent>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QProcess>
#include <QPushButton>
#include <QResizeEvent>
#include <QStringList>
#include <QRegularExpression>
#include <QVBoxLayout>

#include "../analysis/jobs.h"
#include "widgets.h"
#include "wrap_row.h"

namespace lamina::app {

// ---------------------------------------------------------------- a question to lamina
Ask::~Ask() { stop(); }

void Ask::stop() {
    if (!proc_) return;
    QProcess* p = proc_;
    proc_ = nullptr;
    p->disconnect(this);
    p->kill();
    p->waitForFinished(2000);
    delete p;
}

void Ask::start(const std::vector<std::string>& args, Done done) {
    stop();
    done_ = std::move(done);
    proc_ = new QProcess(this);
    connect(proc_, &QProcess::finished, this, [this](int code, QProcess::ExitStatus how) { ended(how == QProcess::NormalExit ? code : -1); });
    connect(proc_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
        if (e == QProcess::FailedToStart) ended(-2);
    });
    QStringList a;
    for (const std::string& s : args) a << qs(s);
    proc_->start(qs(jobs::places().repo + "/lamina"), a);
}

void Ask::ended(int code) {
    QProcess* p = proc_;
    if (!p) return;
    proc_ = nullptr;
    const std::string out = p->readAllStandardOutput().toStdString();
    const QString err = code == -2 ? QString("lamina did not start: build it with make lamina") : QString::fromUtf8(p->readAllStandardError()).trimmed();
    p->deleteLater();
    const Done done = std::move(done_);
    if (done) done(code, out, err);
}

void Ask::wait() {
    if (QProcess* p = proc_) p->waitForFinished(-1);
}

// ---------------------------------------------------------------- what a run takes
QString needs_text(const QString& said) {
    QStringList l = said.split('\n');
    if (!l.isEmpty()) l.removeFirst();                      // (what the rows say)
    QString t = l.join('\n');
    for (const auto& [a, b] : std::initializer_list<std::pair<const char*, const char*>>{
             {"WARNING: ", "⚠  "}, {"NOTE: ", ""}, {": lower --particles or --pm-factor", ": choose fewer particles"},
             {"fewer --redshifts, or another folder", "ask for fewer snapshots, or choose a folder on another disk"},
             {"a smaller --refine or --trace", "choose a smaller refinement"},
             {"; --keep tables leaves only a few MB of each", "; keeping only the tables leaves a few MB of each"}, {" (--min-free-gb)", ""},
             {" (--keep snapshots)", ""}, {" (--keep tables)", ""}, {" (--keep grids)", ""}, {" (--keep all)", ""},
             {"; disk: ", "\ndisk: "}, {"; a snapshot takes ", "\ndisk: a snapshot takes "}, {" Msun", " M⊙"}, {"^3", "³"}})
        t.replace(QString::fromUtf8(a), QString::fromUtf8(b));
    static const QRegularExpression most(R"(about ([\d.]+) GB \(at most ([\d.]+)\))");
    if (const auto m = most.match(t); m.hasMatch() && m.captured(1) == m.captured(2)) t.replace(m.captured(0), "about " + m.captured(1) + " GB");
    l = t.split('\n');
    for (QString& line : l) {
        line = line.trimmed();
        if (line.startsWith("particles: ")) {               // 279960 -> 279,960
            static const QRegularExpression whole(R"((?<![\d.])\d{4,}(?![\d.]))");
            for (auto m = whole.match(line); m.hasMatch(); m = whole.match(line)) line.replace(m.capturedStart(), m.capturedLength(), QLocale(QLocale::English).toString(m.captured().toLongLong()));
        }
        const int first = line.startsWith(QString::fromUtf8("⚠")) ? 3 : 0;
        if (line.size() > first) line[first] = line[first].toUpper();
    }
    return l.join('\n');
}

QString refusal(const QString& said) {
    static const QRegularExpression who("^(lamina [a-z-]+|lamina): ");
    return qs(jobqueue::check_icon("error")) + QString(said).remove(who);
}

RowText::RowText(const char* name) {
    setObjectName(name);
    setWordWrap(true);
    setTextInteractionFlags(Qt::TextSelectableByMouse);
    setAlignment(Qt::AlignLeft | Qt::AlignTop);
}

void RowText::set(const QString& text) {
    setText(text);
    updateGeometry();
}

QSize RowText::sizeHint() const { return {400, std::max(fontMetrics().height(), heightForWidth(width()))}; }

void RowText::resizeEvent(QResizeEvent* e) {
    QLabel::resizeEvent(e);
    if (e->size().width() != e->oldSize().width()) updateGeometry();
}

// ---------------------------------------------------------------- the window
SimWindow::SimWindow(QWidget* parent, const QString& title) : QDialog(parent) {
    setWindowTitle(title);
    column_ = new QVBoxLayout(this);
}

QLabel* SimWindow::add_text() {
    auto* l = new QLabel;
    l->setWordWrap(true);
    column_->addWidget(l);
    return l;
}

QFormLayout* SimWindow::add_form(const QString& title) {
    if (title.isEmpty()) {
        auto* f = new FormLayout;
        column_->addLayout(f);
        return f;
    }
    QGroupBox* g = group(title);
    column_->addWidget(g);
    return form_of(g);
}

QPushButton* SimWindow::make_button(const char* name, const QString& text, const QString& tip, std::function<void()> pressed) {
    auto* b = new QPushButton(text);
    b->setObjectName(name);
    b->setToolTip(tip);
    b->setAutoDefault(false);           // (Return in a field would press the first of them)
    connect(b, &QPushButton::clicked, this, [pressed](bool) { pressed(); });
    return b;
}

QPushButton* SimWindow::button(const char* name) const { return findChild<QPushButton*>(name); }

jobqueue::Built SimWindow::built() const {
    const auto j = job();
    return jobqueue::Built::of(j->kind(), j->to_dict());
}

void SimWindow::add_footer(const std::vector<QPushButton*>& left, const std::vector<QPushButton*>& finished) {
    left_ = left, finished_only_ = finished;
    line_ = new QLabel;
    line_->setObjectName("line");
    line_->setWordWrap(true);
    line_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    line_->setMinimumHeight(line_->fontMetrics().height());      // (room for one line, always: the buttons stay where they are)
    column_->addWidget(line_);
    column_->addStretch(1);
    run_ = make_button("run", "Run", "Runs it now in the run panel, which shows its progress and log and has a Stop button", [this] {
        if (!take_in() || !run_->isEnabled()) return;     // (what was still being typed can have made a mistake of it)
        if (start_job && start_job(built())) accept();
        else say("It did not start: another job is running. Add to queue puts this one behind it.", busy);
    });
    queue_ = make_button("queue", "Add to queue", "Puts it in the run panel's queue, with these settings: the queue runs its jobs one after the other",
                         [this] {
                             if (!take_in() || !queue_->isEnabled()) return;
                             const jobqueue::Built b = built();
                             if (queue_job) queue_job(b);
                             say_queued(b);
                         });
    auto* close = make_button("close", "Close", "", [this] { reject(); });
    auto* row = new QHBoxLayout;
    for (QPushButton* b : left) row->addWidget(b);
    row->addStretch(1);
    for (QPushButton* b : {close, queue_, run_}) row->addWidget(b);
    column_->addLayout(row);
    grow_fields(this);
}

void SimWindow::hand_over(const jobqueue::Built& b) {
    if (start_job && !(busy && busy()) && start_job(b)) return accept();
    if (!queue_job) return;
    queue_job(b);
    say_queued(b);
}

void SimWindow::say_queued(const jobqueue::Built& b) {
    const QString start = queue_button ? queue_button() : QString("Start queue");
    say("Queued: " + qs(b.summary()) + ". " +
            (start.isEmpty() ? QString("It starts by itself after the jobs before it.")
                             : start + ", in the run panel's Queue tab, runs it" + (busy && busy() ? " once the job that is going is done." : ".")),
        [this, folder = b.sim()->run_folder()] { return going && going(folder) == "waiting"; });
}

bool SimWindow::take_in() {
    const std::string was = job()->run_folder();
    before_job();
    const auto j = job();
    if (j->run_folder() == was || found(*j).text.isEmpty()) return true;
    refresh();
    return false;
}

void SimWindow::refresh() {
    if (!line_) return;                 // (still being built)
    if (message_holds_ && !message_holds_()) message_.clear(), message_holds_ = nullptr;
    for (QPushButton* b : left_) b->setEnabled(true);
    update_rows();
    const auto j = job();
    const std::string now = going ? going(j->run_folder()) : "";
    const Found f = found(*j);
    QStringList lines;
    bool can = now.empty();
    if (now == "running") lines << "It is running now: the run panel shows its progress and log.";
    else if (now == "waiting" && message_.isEmpty()) lines << "It waits in the queue (the run panel's Queue tab).";
    else if (now.empty() && !f.text.isEmpty()) lines << f.text;
    if (now.empty() && f.finished && !f.again && !f.more) can = false;
    else if (now.empty())
        for (const auto& [level, text] : j->problems()) {
            // (a choice still to be made is no mistake: the arrow of the Checks list)
            const bool to_do = text.rfind("Choose ", 0) == 0 || text.rfind("Find ", 0) == 0 || text.rfind("No snapshot of this box", 0) == 0;
            if (!f.finished || f.more) lines << qs(jobqueue::check_icon(to_do ? "hint" : level) + text + ".");
            can = can && level != "error";
        }
    can = can && !refused();
    const bool other = busy && busy();
    if (can && other) lines << "Another job is running: Add to queue puts this one behind it.";
    if (!message_.isEmpty()) lines << message_;
    line_->setText(lines.join('\n'));
    run_->setEnabled(can && !other && start_job);
    queue_->setEnabled(can && queue_job);
    for (QPushButton* b : finished_only_) b->setVisible(f.finished && now.empty() && (f.next.empty() || std::find(f.next.begin(), f.next.end(), b) != f.next.end()));
    if (!now.empty())
        for (QPushButton* b : left_) b->setEnabled(false);      // (nothing is written into the folder of a run that is going)
    fit();
}

void SimWindow::changed() {
    message_.clear(), message_holds_ = nullptr;
    refresh();
}

void SimWindow::say(const QString& message, std::function<bool()> holds) {
    message_ = message, message_holds_ = std::move(holds);
    refresh();
}

void SimWindow::fit(bool shrink) {
    for (int i = 0; i < 2; ++i) layout()->activate();       // (a second time for the row texts, whose width the first one sets)
    int h = layout()->totalHeightForWidth(width());
    if (h < 0) h = layout()->totalSizeHint().height();
    if (h > height() || (shrink && h < height())) resize(width(), h);
}

bool SimWindow::event(QEvent* e) {
    // back from another window or program: a run has ended, a download has come in
    if (e->type() == QEvent::WindowActivate) look_again(), refresh();
    return QDialog::event(e);
}

void SimWindow::showEvent(QShowEvent* e) {
    look_again();
    refresh();
    QDialog::showEvent(e);
}

QLabel* path_row(QFormLayout* form, const QString& label, QLineEdit* edit, const std::function<QString()>& pick, bool with_word) {
    QHBoxLayout* row = dir_row(edit, [edit, pick] {
        const QString p = pick();
        if (p.isEmpty()) return;
        edit->setText(p);
        emit edit->textEdited(p);       // (as typed)
    });
    QLabel* word = nullptr;
    if (with_word) {
        word = note();
        word->setWordWrap(false);
        row->addWidget(word);
    }
    form->addRow(label, row);
    return word;
}

}  // namespace lamina::app
