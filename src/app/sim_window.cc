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
#include <QStringList>
#include <QRegularExpression>
#include <QVBoxLayout>

#include "../analysis/jobs/jobs.h"
#include "app_style.h"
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

void Ask::start(const std::vector<std::string>& args, Done done) { launch(jobs::places().repo + "/lamina", args, std::move(done)); }
void Ask::start(const jobs::Step& step, Done done) { launch(step.argv[0], {step.argv.begin() + 1, step.argv.end()}, std::move(done), &step.env); }

void Ask::launch(const std::string& program, const std::vector<std::string>& args, Done done, const jobs::Env* env) {
    stop();
    done_ = std::move(done);
    proc_ = new QProcess(this);
    if (env) {
        QProcessEnvironment all = QProcessEnvironment::systemEnvironment();
        for (const auto& [k, v] : env->items()) all.insert(qs(k), qs(v));
        proc_->setProcessEnvironment(all);
    }
    connect(proc_, &QProcess::finished, this, [this](int code, QProcess::ExitStatus how) { ended(how == QProcess::NormalExit ? code : -1); });
    connect(proc_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
        if (e == QProcess::FailedToStart) ended(-2);
    });
    QStringList a;
    for (const std::string& s : args) a << qs(s);
    proc_->start(qs(program), a);
}

void Ask::ended(int code) {
    QProcess* p = proc_;
    if (!p) return;
    proc_ = nullptr;
    const std::string out = p->readAllStandardOutput().toStdString();
    const QString err = code == -2 ? QString("Lamina did not start: build it in Settings") : QString::fromUtf8(p->readAllStandardError()).trimmed();
    p->deleteLater();
    const Done done = std::move(done_);
    if (done) done(code, out, err);
}

void Ask::wait() {
    if (QProcess* p = proc_) p->waitForFinished(-1);
}

// ---------------------------------------------------------------- what a run takes
namespace {
// a line as a sentence of its own ("z = 1: ..." stays as it is)
QString capital(QString line, int at = 0) {
    if (line.size() > at && !QStringView(line).mid(at).startsWith(u"z = ")) line[at] = line[at].toUpper();
    return line;
}
}  // namespace

QString needs_text(const QString& said) {
    QStringList l = said.split('\n');
    if (!l.isEmpty()) l.removeFirst();                      // (what the rows say)
    l.removeIf([](const QString& s) { return s.trimmed().startsWith("Gadget-4: "); });      // (how it is started)
    QString t = l.join('\n');
    for (const auto& [a, b] : std::initializer_list<std::pair<const char*, const char*>>{
             {"WARNING: ", "⚠  "}, {"NOTE: ", ""}, {" or --pm-factor", ""}, {": lower --particles", ": choose fewer particles"},
             {"fewer --redshifts or another folder", "choose fewer snapshots or another disk"},
             {"fewer --particles or another folder", "choose fewer particles or another disk"},
             {"a smaller --refine or --trace", "choose a smaller refinement"},
             {" (--mem)", ""}, {"; disk: ", "\ndisk: "}, {" Msun", " M⊙"}, {"^3", "³"}, {"sigma_8", "σ8"}, {"LCDM", "ΛCDM"}})
        t.replace(QString::fromUtf8(a), QString::fromUtf8(b));
    t.remove(QRegularExpression(R"( \(a --boxes \d+ --multistream [^)]*\))"));         // (a terminal's way out)
    static const QRegularExpression memory(R"((memory: [\d.e+-]+) GB of this (?:computer|job)'s )");
    t.replace(memory, "\\1 of ");
    l = t.split('\n');
    for (QString& line : l) {
        line = line.trimmed();
        if (line.startsWith("particles: ")) {               // 279960 -> 279,960
            static const QRegularExpression whole(R"((?<![\d.])\d{4,}(?![\d.]))");
            for (auto m = whole.match(line); m.hasMatch(); m = whole.match(line)) line.replace(m.capturedStart(), m.capturedLength(), QLocale(QLocale::English).toString(m.captured().toLongLong()));
        }
        line = capital(line, line.startsWith(QString::fromUtf8("⚠")) ? 3 : 0);
    }
    return l.join('\n');
}

QString refusal(const QString& said) {
    static const QRegularExpression who("^(lamina [a-z-]+|lamina): ");
    return qs(jobqueue::check_icon("error")) + capital(QString(said).remove(who));
}

RowText::RowText(const char* name) {
    setObjectName(name);
    setWordWrap(true);
    setTextInteractionFlags(Qt::TextSelectableByMouse);
    setAlignment(Qt::AlignLeft | Qt::AlignTop);
}

// ---------------------------------------------------------------- the window
SimWindow::SimWindow(QWidget* parent, const QString& title) : QDialog(parent) {
    setWindowTitle(title);
    column_ = boxes(this);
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
    line_ = new SignLabel;
    line_->setObjectName("line");
    line_->setWordWrap(true);
    line_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    line_->setMinimumHeight(line_->fontMetrics().height());      // (room for one line, always: the buttons stay where they are)
    column_->addWidget(line_);
    column_->addStretch(1);
    run_ = make_button("run", "Run", "", [this] {
        if (!take_in() || !run_->isEnabled()) return;     // (what was still being typed can have made a mistake of it)
        if (start_job && start_job(built())) accept();
        else refresh();
    });
    queue_ = make_button("queue", "Add to queue", "", [this] {
        if (!take_in() || !queue_->isEnabled()) return;
        const jobqueue::Built b = built();
        if (queue_job) queue_job(b);
        say_queued(b);
    });
    run_->setProperty(AppStyle::kMain, true);
    auto* close = make_button("close", "Close", "", [this] { reject(); });
    auto* row = beside();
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
    say("Queued: " + qs(b.summary()), [this, folder = b.sim()->run_folder()] { return going && going(folder) == "waiting"; });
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
    if (now == "running") lines << "Running now";
    else if (now == "waiting" && message_.isEmpty()) lines << "Waiting in the queue";
    else if (now.empty() && !f.text.isEmpty()) lines << f.text;
    if (now.empty() && f.finished && !f.again && !f.more) can = false;
    else if (now.empty())
        for (const auto& p : j->problems()) {
            if (!f.finished || f.more) lines << qs(jobqueue::check_icon(p.first) + p.second);
            can = can && !jobs::stops(p);
        }
    can = can && !refused();
    const bool other = busy && busy();
    if (can && other) lines << "Another job is running: use Add to queue";
    if (!message_.isEmpty()) lines << message_;
    line_->say(lines.join('\n'));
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

int SimWindow::needed() {
    // (from the inside out: a box says its new height only once its own rows are laid out)
    const auto inside = findChildren<QWidget*>();
    for (auto w = inside.rbegin(); w != inside.rend(); ++w)
        if ((*w)->layout()) (*w)->layout()->activate();
    layout()->activate();
    const int h = layout()->totalHeightForWidth(width());
    return h < 0 ? layout()->totalSizeHint().height() : h;
}

void SimWindow::fit(bool shrink) {
    const int h = needed();
    setMinimumHeight(h);                             // (and higher when it is made so narrow that its texts wrap: resizeEvent)
    if (shrink && h < height()) resize(width(), h);
}

void SimWindow::resizeEvent(QResizeEvent* e) {
    QDialog::resizeEvent(e);
    if (e->size().width() != e->oldSize().width()) setMinimumHeight(needed());
}

bool SimWindow::event(QEvent* e) {
    // back from another window or program: a run has ended, a download has come in
    if (e->type() == QEvent::WindowActivate) look_again(), refresh();
    return QDialog::event(e);
}

void SimWindow::showEvent(QShowEvent* e) {
    look_again();
    refresh();
    if (!std::exchange(seen_, true)) fit(true);      // (its first texts asked for more room, before their width was known)
    QDialog::showEvent(e);
}

void path_row(QFormLayout* form, const QString& label, QLineEdit* edit, const std::function<QString()>& pick) {
    QHBoxLayout* row = dir_row(edit, [edit, pick] {
        const QString p = pick();
        if (p.isEmpty()) return;
        edit->setText(p);
        emit edit->textEdited(p);       // (as typed)
    });
    form->addRow(label, row);
}

}  // namespace lamina::app
