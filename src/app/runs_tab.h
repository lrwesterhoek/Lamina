// The Runs tab: every output set on disk, read back from its run log (lamina::runlog), with its settings, the
// attempt after it and what to know before using it. The Qt port of tests/reference/gui/runs_view.py's RunsBrowser.
#pragma once
#include <functional>
#include <map>
#include <utility>
#include <string>
#include <vector>

#include <QWidget>
class QShowEvent;

#include "../analysis/runlog.h"

class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QTableWidget;
class QTimer;

namespace lamina::app {

// The table's columns, as runs_view.py has them. Voids: the state of the run's lamina void catalogue (the one Explore
// reads, in the analysis cache's lamina folder), where the launcher shows its Python pipeline's cache.
inline const char* const kRunsColumns[] = {"Simulation", "Snap", "Output", "Grid", "Options", "Finished",
                                           "Wall", "Peak", "Size", "Voids", "Status"};
inline constexpr int kVoidsColumn = 9;

// One record's row texts and its status colour level ('ok', 'warning', 'info', 'error').
std::vector<std::string> runs_row(const runlog::RunRecord& r, std::string* level = nullptr);
// The detail pane's text for one record.
std::string runs_detail(const runlog::RunRecord& r);
// Whether a record passes the filter's words (all of them, lower case, in its text; void_state: its Voids state).
bool runs_match(const runlog::RunRecord& r, const std::string& filter, const std::string& void_state = "");
// The Voids cell of a state ('cached', 'stale', 'absent', 'error'; '' while unknown).
std::string void_text(const std::string& state);
// One void catalogue's state from 'lamina voids <density> --status --cache-dir <cache>': (state, why).
std::pair<std::string, std::string> void_state_of(const std::string& density, const std::string& cache_dir);

class RunsTab : public QWidget {
public:
    using Folders = std::function<std::vector<std::string>()>;
    RunsTab(std::function<std::string()> data_root, Folders extra_dirs, QWidget* parent = nullptr);

    void reload();                                  // scan in the background; the table fills when it is done
    void reload_now();                              // scan on this thread (tests, the first fill)
    const std::vector<runlog::RunRecord>& records() const { return records_; }
    QTableWidget* table() const { return table_; }
    QPlainTextEdit* detail() const { return detail_; }
    QLineEdit* filter() const { return filter_; }
    // the buttons by name: refresh, log, load, explore, voids, meanfield, copies, reveal, trash (the Runs menu)
    QPushButton* button(const std::string& what) const {
        return what == "refresh" ? b_refresh_ : what == "log" ? b_log_ : what == "load" ? b_load_
             : what == "explore" ? b_explore_ : what == "voids" ? b_voids_ : what == "meanfield" ? b_meanfield_
             : what == "copies" ? b_copies_
             : what == "reveal" ? b_reveal_ : b_trash_;
    }
    std::function<void(const std::string&)> on_message;   // a line for the status bar
    std::function<void(const runlog::RunRecord&)> on_load_settings;   // Load settings: into the Grids / Custom tab
    std::function<void(const runlog::RunRecord&)> on_build_voids;     // Build void catalogue: a queued job
    std::function<void(const runlog::RunRecord&)> on_build_meanfield; // Write mean-field grids: a queued job
    std::function<void(const runlog::RunRecord&)> on_build_copies;    // Make fast-read copies: a queued job
    std::function<void(const std::string&)> on_explore;               // Explore: the output root '<dir>/<prefix>'
    std::function<void()> on_rescanned;      // the runs were looked for again (Refresh, Move to Trash, a job's end)
    bool void_status = true;           // ask lamina for each run's catalogue state after a scan (tests: off)
    const std::map<std::string, std::pair<std::string, std::string>>& void_states() const { return void_states_; }
    void void_status_now();            // the states on this thread (tests)

protected:
    void showEvent(QShowEvent* e) override;  // shown again after a hidden 30 s tick: rescan

private:
    void fill();
    void show_detail();
    const runlog::RunRecord* selected() const;
    void open_log();
    void reveal();
    void trash();
    void start_void_status();
    std::pair<std::string, std::string> void_state(const runlog::RunRecord& r) const;   // ('', '') while unknown

    std::function<std::string()> data_root_;
    Folders extra_dirs_;
    std::vector<runlog::RunRecord> records_;
    std::vector<size_t> rows_;                      // table row -> index into records_
    int generation_ = 0;
    QLineEdit* filter_;
    QPushButton *b_refresh_, *b_log_, *b_load_, *b_explore_, *b_voids_, *b_meanfield_, *b_copies_, *b_reveal_, *b_trash_;
    std::map<std::string, std::pair<std::string, std::string>> void_states_;   // record path -> (state, why)
    int void_gen_ = 0;
    bool stale_ = false;                            // a 30 s tick came while hidden
    QTableWidget* table_;
    QPlainTextEdit* detail_;
    QLabel* summary_;
    QTimer* timer_;
};

}  // namespace lamina::app
