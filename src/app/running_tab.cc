#include "running_tab.h"

#include "../posix_compat.h"
#include "off_window.h"
#include "run_panel.h"

#include <algorithm>
#include <cerrno>
#include <cstring>

#include <QAbstractItemView>
#include <QApplication>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QPushButton>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>

#include "app_style.h"
#include "widgets.h"

namespace lamina::app {

namespace mc = lamina::machine;

namespace {

QString q(const std::string& s) { return QString::fromStdString(s); }
const std::vector<int> kNumbers{1, 3, 5, 6, 7, 8};      // of kRunningColumns

bool same_entry(const mc::RunningEntry& a, const mc::RunningEntry& b) {
    return a.pid == b.pid && a.output == b.output;
}

}  // namespace

MachineReading read_machine() {
    MachineReading r;
    r.mem = mc::memory_status();
    r.procs = mc::dtfe_processes(0.0);
    r.running = mc::running_now({}, r.procs);
    return r;
}

RunningTab::RunningTab(QWidget* parent) : QWidget(parent) {
    auto* v = new QVBoxLayout(this);
    const int ncol = int(std::size(mc::kRunningColumns));
    table_ = new QTableWidget(0, ncol);
    QStringList heads;
    for (const char* c : mc::kRunningColumns) heads << c;
    table_->setHorizontalHeaderLabels(heads);
    line_up_right(table_, kNumbers);
    table_->verticalHeader()->setVisible(false);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setStretchLastSection(true);
    table_->setColumnHidden(ncol - 1, true);         // (until a row says more than 'running': show_entries)
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] { sync(); });
    v->addWidget(table_, 1);
    auto* row = beside();
    b_stop_ = new QPushButton("Stop\xE2\x80\xA6");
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
    // (a reading that fails shows as unknown, never ends the polling)
    off_window(this, read_machine, [](RunningTab& x, MachineReading&& res) { x.known(std::move(res)); });
}

void RunningTab::poll_now() { known(read_machine()); }

void RunningTab::known(MachineReading res) {
    busy_ = false;
    if (on_memory) on_memory(res);
    show_entries(std::move(res.running));
}

void RunningTab::show_entries(std::vector<mc::RunningEntry> entries) {
    std::optional<mc::RunningEntry> keep;
    if (const auto* s = selected()) keep = *s;
    entries_ = std::move(entries);
    table_->setRowCount(0);
    const int last = int(std::size(mc::kRunningColumns)) - 1;
    bool more = false;                               // (the State of all of them is 'running', but for GPU retries)
    for (int k = 0; k < int(entries_.size()); k++) {
        const auto& e = entries_[size_t(k)];
        table_->insertRow(k);
        const auto cells = mc::running_cells(e);
        for (int c = 0; c < int(cells.size()); c++) {
            auto* it = new QTableWidgetItem(q(cells[size_t(c)]));
            if (c == last) more |= cells[size_t(c)] != e.state;
            if (std::find(kNumbers.begin(), kNumbers.end(), c) != kNumbers.end()) it->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
            if (!e.output.empty()) it->setToolTip(q(e.output));
            table_->setItem(k, c, it);
        }
    }
    table_->setColumnHidden(last, !more);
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
    const bool run = e->name.find("DTFE") != std::string::npos || e->name == "lamina run";
    const std::string lost = run ? "\n\nIts outputs so far are not kept as a finished run." : "";
    if (!question(this, run ? "Stop run" : "Stop", q("Stop " + what + "?" + lost), "Stop", Return::no)) return;
    looks_.ask("", [this, pid, what] {
        const auto tree = process_tree(pid);                       // (deepest first: a batch waits for the run it started)
        for (size_t k = tree.size(); k-- > 1;) ::kill(pid_t(tree[k]), SIGTERM);
        const std::string said = ::kill(pid_t(pid), SIGTERM) == 0 ? "Stopping " + what : "Could not stop " + what + ": " + std::strerror(errno);
        return [this, said] {
            if (on_message) on_message(said);
        };
    });
}

}  // namespace lamina::app
