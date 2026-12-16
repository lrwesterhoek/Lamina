// The 'Running now' tab: every DTFE / PS-DTFE run on this machine, wherever it was started (a terminal, nohup, the
// app), with its progress, ETA and memory, and the runs that died leaving a progress file; the memory strip's text
// comes from the same reading (lamina::machine). The Qt port of tests/reference/gui/runs_view.py's RunningNow and the
// launcher's machine poll (app.py _poll_machine).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include <QWidget>

#include "../analysis/machine.h"

class QLabel;
class QPushButton;
class QTableWidget;
class QTimer;

namespace lamina::app {

// One reading of the machine: memory, the DTFE binaries, the runs going and died.
struct MachineReading {
    machine::Memory mem;
    machine::Processes procs;
    std::vector<machine::RunningEntry> running;
    std::string memory_text() const { return machine::memory_text(mem, &procs); }
};
MachineReading read_machine(const std::string& data_root, const std::vector<std::string>& extra_dirs);

class RunningTab : public QWidget {
public:
    using Folders = std::function<std::vector<std::string>()>;
    RunningTab(std::function<std::string()> data_root, Folders extra_dirs, QWidget* parent = nullptr);

    void poll();                                    // read the machine in the background (every 5 s on its own)
    void poll_now();                                // read it on this thread (tests, the first fill)
    void show_entries(std::vector<machine::RunningEntry> entries);
    const std::vector<machine::RunningEntry>& entries() const { return entries_; }
    QTableWidget* table() const { return table_; }
    QLabel* note() const { return note_; }
    std::function<void(const std::string&)> on_message;       // a line for the status bar
    std::function<void(const std::string&)> on_memory;        // the memory strip's text, after each reading

private:
    void known(MachineReading res);
    const machine::RunningEntry* selected() const;
    void sync();
    void stop();

    std::function<std::string()> data_root_;
    Folders extra_dirs_;
    std::vector<machine::RunningEntry> entries_;
    bool busy_ = false;
    QTableWidget* table_;
    QPushButton* b_stop_;
    QLabel* note_;
    QTimer* timer_;
};

}  // namespace lamina::app
