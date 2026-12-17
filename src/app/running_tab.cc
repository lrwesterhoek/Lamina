#include "running_tab.h"

#include "../posix_compat.h"

#include <cerrno>
#include <cstring>
#include <thread>

#include <QAbstractItemView>
#include <QApplication>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMessageBox>
#include <QPointer>
#include <QPushButton>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

namespace lamina::app {

namespace mc = lamina::machine;

namespace {

QString q(const std::string& s) { return QString::fromStdString(s); }

bool same_entry(const mc::RunningEntry& a, const mc::RunningEntry& b) {
    return a.pid == b.pid && a.output == b.output;
}

}  // namespace

MachineReading read_machine(const std::string& data_root, const std::vector<std::string>& extra_dirs) {
    MachineReading r;
    r.mem = mc::memory_status();
    r.procs = mc::dtfe_processes(0.0);
    r.running = mc::running_now(mc::progress_files(data_root, extra_dirs), r.procs);
    return r;
}

RunningTab::RunningTab(std::function<std::string()> data_root, Folders extra_dirs, QWidget* parent)
    : QWidget(parent), data_root_(std::move(data_root)), extra_dirs_(std::move(extra_dirs)) {
    auto* v = new QVBoxLayout(this);
    const int ncol = int(std::size(mc::kRunningColumns));
    table_ = new QTableWidget(0, ncol);
    QStringList heads;
    for (const char* c : mc::kRunningColumns) heads << c;
    table_->setHorizontalHeaderLabels(heads);
    table_->verticalHeader()->setVisible(false);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setStretchLastSection(true);
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] { sync(); });
    v->addWidget(table_, 1);
    auto* row = new QHBoxLayout;
    b_stop_ = new QPushButton("Stop\xE2\x80\xA6");
    b_stop_->setToolTip("End the selected run (SIGTERM to the program; its run script keeps the log of the attempt as "
                        "a failed one)");
    connect(b_stop_, &QPushButton::clicked, this, [this] { stop(); });
    row->addWidget(b_stop_);
    note_ = new QLabel(q(mc::running_note({})));
    note_->setStyleSheet("color: gray");
    note_->setWordWrap(true);
    row->addWidget(note_, 1);
    v->addLayout(row);
    timer_ = new QTimer(this);
    timer_->setInterval(5000);
    connect(timer_, &QTimer::timeout, this, [this] { poll(); });
    timer_->start();
    sync();
}

void RunningTab::poll() {
    if (busy_) return;
    busy_ = true;
    const std::string root = data_root_();
    const auto dirs = extra_dirs_();
    QPointer<RunningTab> self(this);
    std::thread([self, root, dirs] {
        MachineReading res;
        try {
            res = read_machine(root, dirs);
        } catch (const std::exception&) {     // a reading that fails shows as unknown, never ends the polling
        }
        QMetaObject::invokeMethod(
            qApp,
            [self, res = std::move(res)]() mutable {
                if (self) self->known(std::move(res));
            },
            Qt::QueuedConnection);
    }).detach();
}

void RunningTab::poll_now() { known(read_machine(data_root_(), extra_dirs_())); }

void RunningTab::known(MachineReading res) {
    busy_ = false;
    if (on_memory) on_memory(res.memory_text());
    show_entries(std::move(res.running));
}

void RunningTab::show_entries(std::vector<mc::RunningEntry> entries) {
    std::optional<mc::RunningEntry> keep;
    if (const auto* s = selected()) keep = *s;
    entries_ = std::move(entries);
    table_->setRowCount(0);
    const int last = int(std::size(mc::kRunningColumns)) - 1;
    for (int k = 0; k < int(entries_.size()); k++) {
        const auto& e = entries_[size_t(k)];
        table_->insertRow(k);
        const auto cells = mc::running_cells(e);
        for (int c = 0; c < int(cells.size()); c++) {
            auto* it = new QTableWidgetItem(q(cells[size_t(c)]));
            if (c == last) it->setForeground(e.state == "died" ? QColor("#c62828") : QColor("#2e7d32"));
            if (!e.output.empty()) it->setToolTip(q(e.output));
            table_->setItem(k, c, it);
        }
    }
    note_->setText(q(mc::running_note(entries_)));
    if (keep)
        for (int k = 0; k < int(entries_.size()); k++)
            if (same_entry(entries_[size_t(k)], *keep)) table_->selectRow(k);
    sync();
}

const mc::RunningEntry* RunningTab::selected() const {
    const auto rows = table_->selectionModel() ? table_->selectionModel()->selectedRows() : QModelIndexList{};
    if (rows.isEmpty()) return nullptr;
    const int k = rows.first().row();
    return (k >= 0 && size_t(k) < entries_.size()) ? &entries_[size_t(k)] : nullptr;
}

void RunningTab::sync() {
    const auto* e = selected();
    b_stop_->setEnabled(e && e->state == "running" && !e->pid.is_null() && mc::py_str(e->pid) != "0");
}

void RunningTab::stop() {
    const auto* e = selected();
    if (!e || e->state != "running" || !e->pid.is_int64() || e->pid.as_int64() <= 0) return;
    const auto pid = e->pid.as_int64();
    std::string what = (e->name.empty() ? std::string("the run") : e->name) + " (pid " + std::to_string(pid) + ")";
    if (!e->sim.empty() && e->snap) {
        char b[32];
        std::snprintf(b, sizeof b, "%03lld", static_cast<long long>(*e->snap));
        what += " on " + e->sim + " snapshot " + b;
    }
    if (QMessageBox::question(this, "Stop run", q("Stop " + what + "?\n\nIts outputs so far are not kept as a finished "
                                                   "run.")) != QMessageBox::Yes)
        return;
    if (::kill(pid_t(pid), SIGTERM) == 0) {
        if (on_message) on_message("sent stop to " + what);
    } else if (on_message) {
        on_message("could not stop " + what + ": [Errno " + std::to_string(errno) + "] " + std::strerror(errno));
    }
}

}  // namespace lamina::app
