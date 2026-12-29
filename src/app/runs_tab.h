// The table of the runs, on the Runs tab and in a window over Explore's map: every output set on disk, read back from its
// run log (lamina::runlog) and its grids (explore::find_outputs), with its settings, the attempt after it and what to know
// before using it.
#pragma once
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QDialog>
#include <QHBoxLayout>
#include <QWidget>
class QShowEvent;

#include "../analysis/explore/explore_data.h"
#include "../analysis/runs/runlog.h"
#include "app_style.h"
#include "looks.h"

class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QTableWidget;
class QTimer;

namespace lamina::app {

struct MissingFile;

// The table's columns. Voids: the state of the run's lamina void catalogue (the one Explore reads, in the analysis cache's
// lamina folder).
enum RunsColumn { C_SIM, C_BOX, C_PARTICLES, C_Z, C_SNAP, C_OUTPUT, C_GRID, C_STATUS, C_METHOD, C_FINISHED, C_TIME, C_MEMORY, C_SIZE, C_VOIDS, C_N };
inline const char* const kRunsColumns[C_N] = {"Simulation", "Box (Mpc)", "Particles", "Redshift", "Snapshot", "Output", "Grid",
                                              "Status",     "Method",    "Finished",  "Time",     "Memory",   "Size",   "Voids"};

enum class RunState { ok, out_of_date, failed, resumable, running };
RunState run_state(const runlog::RunRecord& r);

// One output '<dir>/<prefix>': its run log, its grids, or both, and its row.
struct RunRow {
    std::string root;
    std::optional<runlog::RunRecord> log;
    std::shared_ptr<const explore::OutputSet> set;     // never null; without files: no grids that Explore can show
    std::array<std::string, C_N> text;                 // (Voids: empty, RunsTab's own)
    std::array<std::optional<double>, C_N> key;        // what the column is sorted by where that is not the text
    std::optional<RunState> state;                     // (nullopt: no log)
    std::string notes;                                 // what the state means for this run
    bool then_failed = false;                          // a later attempt at this output failed; these grids are the earlier run's
    std::string own_log;                               // the '<output>.runlog' there although its run could not be read

    bool grids() const { return static_cast<bool>(*set); }
    double bytes() const { return key[C_SIZE].value_or(0); }
    std::string log_path() const { return log ? log->path : own_log; }      // '' none
};
// The rows of these logs and outputs; an output with a log is one row.
std::vector<RunRow> run_rows(std::vector<runlog::RunRecord> logs, const std::vector<std::shared_ptr<explore::OutputSet>>& sets);
// The detail pane's text; voids: the state and why, as void_state_of.
std::string runs_detail(const RunRow& r, const std::pair<std::string, std::string>& voids = {});
// Whether a row passes the filter's words (all of them, in its cells, its kind or its path below 'top'; 1024^3 finds
// 1024³).
bool runs_match(const RunRow& r, const std::string& filter, const std::string& void_state = "", const std::string& top = "");
// The Voids cell of a state of 'lamina voids --status' ('cached', 'stale', 'absent'), 'error', or '' while unknown.
std::string void_text(const std::string& state);
// One void catalogue's state from 'lamina voids <density> --status --cache-dir <cache>': (state, why).
std::pair<std::string, std::string> void_state_of(const std::string& density, const std::string& cache_dir);

class RunsTab : public QWidget {
public:
    using Folders = std::function<std::vector<std::string>()>;
    // opened: the outputs opened by hand in Explore ('<dir>/<prefix>')
    RunsTab(std::function<std::string()> data_root, Folders extra_dirs, Folders opened, QWidget* parent = nullptr);

    void reload();                                  // scan in the background; the table fills when it is done
    void reload_now();                              // scan on this thread (tests)
    bool settled() const { return scans_.idle() && voids_.idle() && files_.idle(); }     // all is known that it shows (tests)
    void root_changed();                            // another data folder: its runs, at once
    void show_rows_of(const RunsTab& other);        // the rows another table has, until its own scan
    const std::vector<RunRow>& rows() const { return *rows_; }
    const RunRow* selected() const;                 // the run selected (nullptr: none, or several)
    std::vector<const RunRow*> chosen() const;      // every run selected, as they stand in the table
    void select(const std::vector<std::string>& roots);     // (none of them there: no change)
    QTableWidget* table() const { return table_; }
    QPlainTextEdit* detail() const { return detail_; }
    QLineEdit* filter() const { return filter_; }
    QLabel* summary() const { return summary_; }
    // a window's button at the right of the row under the table, which stands as far under it as in any window
    void add_last(QWidget* w) {
        foot_->addWidget(w, 0, Qt::AlignTop);
        foot_->setContentsMargins(0, sizes::kBetween - sizes::kRow, 0, 0);
    }
    // the buttons by name: log, load, explore, missing, reveal, trash
    QPushButton* button(const std::string& what) const {
        return what == "log" ? b_log_ : what == "load" ? b_load_
             : what == "explore" ? b_explore_ : what == "missing" ? b_missing_ : what == "reveal" ? b_reveal_ : b_trash_;
    }
    std::function<void(const std::string&)> on_message;   // a line for the status bar
    std::function<void(const runlog::RunRecord&)> on_load_settings;   // Load settings: onto the Grids tab
    std::function<void(const std::string& kind, const boost::json::object& spec)> queue_job;    // Make missing files…
    std::function<void(const std::string&)> on_explore;               // Open in Explore: the output root '<dir>/<prefix>'
    std::function<void()> on_rescanned;      // the runs were looked for again
    bool void_status = true;           // ask lamina for each run's catalogue state after a scan (tests: off)
    const std::map<std::string, std::pair<std::string, std::string>>& void_states() const { return void_states_; }
    void void_status_now();            // the states on this thread (tests)

protected:
    void showEvent(QShowEvent* e) override;  // rescans
    bool eventFilter(QObject* o, QEvent* e) override;

private:
    using Rows = std::shared_ptr<const std::vector<RunRow>>;
    // a line of the table as it is drawn: one that stays the same is left alone when the runs were looked for again
    struct Line {
        std::string root;
        std::array<std::string, C_N> text;
        std::array<std::optional<double>, C_N> key;
        std::optional<RunState> state;
        bool then_failed = false;
        std::string notes, void_state, void_why;
        bool operator==(const Line& o) const = default;
    };
    Line line_of(const RunRow& r) const;
    void draw(int row, size_t line);                 // line 'line' of lines_ into the table's 'row'
    void scanned(Rows rows);
    void set_rows(Rows rows);                        // the runs selected stay selected
    std::vector<std::string> chosen_roots() const;
    void fill();
    void show_detail();
    void open_log();
    void open_in_explore();
    void open_chosen();                              // in Explore, else its log
    void reveal();
    void trash();
    void to_trash(const std::vector<std::string>& files);
    void make_missing();
    struct Incomplete {
        runlog::RunRecord record;
        std::string title, root;
        std::vector<MissingFile> missing;
    };
    void ask_missing(const std::vector<Incomplete>& todo, double free, const std::string& data_root);      // the window 'Make missing files'
    std::vector<std::shared_ptr<const explore::OutputSet>> outputs() const;      // every row's
    void start_void_status();
    std::pair<std::string, std::string> void_state(const RunRow& r) const;   // ('', '') while unknown

    std::function<std::string()> data_root_;
    Folders extra_dirs_, opened_;
    Rows rows_ = std::make_shared<const std::vector<RunRow>>();
    std::vector<Line> lines_;                        // the table's (a row's first cell holds which)
    std::vector<size_t> run_of_;                     // ... each one's place in rows_
    Looks scans_{this}, voids_{this}, files_{this};
    QLineEdit* filter_;
    QPushButton *b_log_, *b_load_, *b_explore_, *b_missing_, *b_reveal_, *b_trash_;
    std::map<std::string, std::pair<std::string, std::string>> void_states_;   // the log's path -> (state, why)
    bool voids_asked_ = false;
    std::string root_;                              // the data folder looked through
    QTableWidget* table_;
    QPlainTextEdit* detail_;
    QLabel* summary_;
    QHBoxLayout* foot_;
    QTimer* timer_;
};

// The same table in a window of its own, over Explore's map.
class RunsWindow : public QDialog {
public:
    RunsWindow(RunsTab* table, QWidget* parent);
    RunsTab* table() const { return table_; }

private:
    RunsTab* table_;
};

}  // namespace lamina::app
