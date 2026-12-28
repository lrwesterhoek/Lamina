// The 'Running now' tab: every DTFE / PS-DTFE run, simulation, stack and void search on this machine, wherever it was
// started (a terminal, nohup, the app), with its progress, time left and memory; the memory strip's text comes from the same
// reading (lamina::machine). The Qt port of tests/reference/gui/runs_view.py's RunningNow and the
// launcher's machine poll (app.py _poll_machine).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include <QWidget>

#include "../analysis/machine.h"
#include "looks.h"

class QLabel;
class QPushButton;
class QTableWidget;
class QTimer;

namespace lamina::app {

// One reading of the machine: memory, the programs, the runs going.
struct MachineReading {
    machine::Memory mem;
    machine::Processes procs;
    std::vector<machine::RunningEntry> running;
    std::string memory_text() const { return machine::memory_text(mem, &procs); }
};
MachineReading read_machine();

class RunningTab : public QWidget {
public:
    explicit RunningTab(QWidget* parent = nullptr);

    void poll();                                    // read the machine in the background (every 5 s on its own)
    void poll_now();                                // read it on this thread (tests, the first fill)
    void show_entries(std::vector<machine::RunningEntry> entries);
    const std::vector<machine::RunningEntry>& entries() const { return entries_; }
    QTableWidget* table() const { return table_; }
    QLabel* note() const { return note_; }
    std::function<void(const std::string&)> on_message;       // a line for the status bar
    std::function<void(const MachineReading&)> on_memory;     // the memory strip, after each reading

private:
    void known(MachineReading res);
    const machine::RunningEntry* selected() const;
    void sync();
    void stop();

    Looks looks_{this};
    std::vector<machine::RunningEntry> entries_;
    bool busy_ = false;
    QTableWidget* table_;
    QPushButton* b_stop_;
    QLabel* note_;
    QTimer* timer_;
};

}  // namespace lamina::app
