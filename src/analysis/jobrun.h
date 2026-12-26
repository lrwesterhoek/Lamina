// A launcher job while it runs, without Qt: its steps one after the other, the progress lines of their output turned
// into the run panel's texts (status, snapshot count, progress bar, clock), the log (progress fragments taken
// out), the run log beside the outputs ('<log>.partial', put in place when the step ends: the run-log contract) and
// the finish (what failed, the failure banner's diagnoses). The Qt app starts the processes and shows the texts;
// tests/reference/gui/app_run.py (RunMixin) does the same until the app replaces it, and tests/py_lamina_jobrun_test.py holds
// the two to the same log and texts.
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../split_log.h"
#include "jobs.h"
#include "runlog.h"

namespace lamina::jobrun {

namespace json = boost::json;

// ---- one chunk of a step's output read for progress (runspec.parse_progress)
struct Progress {
    std::optional<int64_t> snapshot;                           // 'Processing snapshot N' (the last)
    std::optional<int64_t> done, total, percent;               // '[partitions d/t | p%] elapsed E, ETA ~X' (the last)
    std::string elapsed, eta;                                  // ... eta 'done' when the line says so
    bool snapshot_finished = false;                            // 'processed successfully'
    std::vector<std::pair<std::string, int64_t>> downloaded;   // wget -nv lines: (path, bytes)
    std::optional<std::pair<int64_t, int64_t>> chunk;          // lamina merge '  [k/N] '
    int64_t problem = 0;                                       // lines that report a problem (runspec.PROBLEM)
    std::optional<int64_t> planned;                            // snapshots the pipeline announces
    std::optional<std::string> sim;                            // '== <sim>: snapshots'
    std::optional<std::pair<int64_t, int64_t>> slices;         // a stack's 'slices k/N', '| k/N written'
    std::string slices_eta;                                    // ... ', ETA <t> (about HH:MM)' as '<t> (HH:MM)'
    bool has_slices_eta = false;
    bool only_slices = false;                                  // the line says nothing else: not for the log
};
Progress parse_progress(std::string_view text);
json::object progress_json(const Progress& p);                 // the Python dict's keys, for the tests
std::string strip_progress(std::string_view line);             // runspec.PROGRESS.sub('', line)
bool problem_line(std::string_view line);                      // runspec.PROBLEM.search
std::string py_strip(std::string_view s);                      // str.strip()

// ---- clocks (app.py)
std::string clock_text(double sec);                            // '0:07', '12:40', '2:05:09'
std::string took_text(double sec);                             // '7 s', '12 min 40 s', '2 h 05 min'
std::string hhmm_in(double seconds_from_now);                  // the local time then, 'HH:MM'

// ---- keeping the Mac awake while a step runs (macOS: caffeinate -w <pid>; none for the self-caffeinated scripts)
bool self_caffeinated(const std::vector<std::string>& argv);
std::vector<std::string> keep_awake_argv(const std::vector<std::string>& argv, int64_t pid);

// ---- the run panel's texts
struct Panel {
    std::string status = "Idle", snap_label, clock;
    int64_t bar_min = 0, bar_max = 1, bar_value = 0;
    std::string bar_format;
};

// What to do next: start a step (its index), or the job has ended.
struct Next {
    bool finished = false;
    int index = -1;
};

struct Finish {
    int steps = 0, ok = 0;
    bool stopped = false;
    std::vector<int64_t> failed_codes;
    std::vector<runlog::Diagnosis> diagnoses;   // the failure banner (none after Stop or success)
    std::string notify_title, notify_text;      // the desktop notification ('' after Stop); the text goes after the job's title
    std::string took;
};

// One job's run. The caller starts each step's process when next() says so and feeds its output and its end back.
class Run {
public:
    // 'grids_sim': the simulation a Grids job names in 'Running <sim> snapshot NNN' ('' for the other tabs);
    // total_snaps / total_known: the snapshots the job will compute, when known up front (a Grids job).
    Run(std::vector<jobs::Step> steps, std::string grids_sim, int64_t total_snaps, bool total_known,
        std::optional<double> per_snap_prior = std::nullopt);
    ~Run();
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    std::function<void(const std::string&)> append_log;    // QPlainTextEdit.appendPlainText
    std::function<void()> log_path_changed;                // the newest run-log file moved (Open run log)
    std::function<double()> now;                           // a monotonic clock in seconds (tests pin it)
    // the progress bar's calls in the order the Python makes them (QProgressBar's own rules for a value outside its
    // range then give the same bar); by default they only set panel()'s bar fields
    std::function<void(int64_t, int64_t)> bar_range;
    std::function<void(int64_t)> bar_value;
    std::function<void(const std::string&)> bar_format;

    void begin();                                           // the job starts: its clock (then next())
    Next next();                                            // after begin and after each step's end
    void output(std::string_view raw);                      // the step's merged stdout + stderr, as read
    void failed_to_start(const std::string& error_string);  // QProcess::FailedToStart
    void finished(int64_t code, bool normal_exit);          // the step's process ended
    void stop();                                            // Stop pressed: the process is being ended
    void tick();                                            // the 1 s clock
    Finish finish();                                        // when next() says finished

    const Panel& panel() const { return panel_; }
    const std::vector<jobs::Step>& steps() const { return steps_; }
    int step_index() const { return step_i_; }
    bool stopping() const { return stopping_; }
    const std::string& last_log_path() const { return last_log_path_; }
    const std::string& summary() const { return summary_; }
    int64_t problems() const { return problems_; }
    const std::string& job_text() const { return job_text_; }
    const std::vector<std::pair<std::string, int64_t>>& results() const { return results_; }
    std::string time_left() const;                          // '~13 min left', 'this snapshot ~2 min left', else '1:20 elapsed'

private:
    void consume(const std::vector<std::string>& lines);
    void simulation_progress(const std::string& line);
    void sum_counts();
    void close_tee(std::optional<int64_t> code);
    void find_driver_log();
    std::optional<double> job_left(double t) const;
    std::string left_text(double t) const;       // '~13 min left (done ~15:20)', 'this snapshot ~2 min left', '' while unknown
    void set_step_left(std::optional<double> seconds = std::nullopt);

    std::vector<jobs::Step> steps_;
    std::string grids_sim_;
    int64_t total_snaps_ = 0;
    bool total_known_ = false;
    std::optional<double> per_snap_prior_;
    int step_i_ = -1;
    std::vector<std::pair<std::string, int64_t>> results_;
    Panel panel_;
    std::string buffer_, job_text_, summary_;
    std::vector<std::pair<std::string, int64_t>> counts_;      // sum_counts: (" processed", their sum)
    bool stopping_ = false;
    int64_t box_ = 0, boxes_ = 0;                // of a set of boxes
    int64_t snaps_started_ = 0, snaps_ok_ = 0, dl_files_ = 0, dl_bytes_ = 0, problems_ = 0;
    std::FILE* tee_ = nullptr;
    splitLog::Reader logs_;
    std::string tee_path_, last_log_path_, driver_root_;     // driver_root_: the output that the step's own driver makes
    std::optional<double> job_t0_;
    std::optional<std::pair<double, double>> step_eta_;      // the step's own time left, and when it said so
    std::vector<double> snap_t0s_;
    std::set<size_t> snaps_skipped_;             // of those, the ones that computed nothing
};

}  // namespace lamina::jobrun
