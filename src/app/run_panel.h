// The run panel beside the job tabs: Checks, Run / Add to queue / Check memory / Stop with the run's state, the
// progress row (snapshot count, bar, ETA, clock), the failure banner and the result tabs (Log, then the others the
// window adds: Runs, Running now). It runs a job's steps one after the other as QProcesses; what their output means
// (lamina::jobrun::Run) is shared with 'lamina job progress'. The Qt port of tests/reference/gui/app_run.py's RunMixin.
#pragma once
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QTextCursor>
#include <QWidget>

#include "../analysis/jobqueue.h"
#include "../analysis/jobrun.h"

class QCheckBox;
class QFrame;
class QHBoxLayout;
class QLabel;
class QLineEdit;
class QListWidget;
class QPlainTextEdit;
class QProcess;
class QProgressBar;
class QPushButton;
class QTabWidget;
class QTimer;
class QToolButton;

namespace lamina::app {

namespace json = boost::json;

std::vector<std::string> notify_command(const std::string& title, const std::string& text);
std::vector<int64_t> process_tree(int64_t pid);            // pid and every process below it

// One job to run: its steps and what the panel needs to know of it.
struct JobToRun {
    std::vector<jobs::Step> steps;
    std::string grids_sim;                 // a Grids job's simulation ('Running <sim> snapshot NNN'), else ''
    int64_t total_snaps = 0;               // the snapshots it computes, when known up front
    bool total_known = false;
    std::optional<double> per_snap_prior;  // seconds per snapshot from earlier runs (the ETA before one is done)
    std::string kind;                      // the job's kind (data, grids, custom, pipeline, plots, voids)
    json::object spec;                     // its settings (to_dict), for what the window does at its start and end
    std::string title;                     // in the status bar
};
using QueuedPtr = std::shared_ptr<jobqueue::QueuedJob>;

class RunPanel : public QWidget {
public:
    explicit RunPanel(QWidget* parent = nullptr);
    ~RunPanel() override;

    bool start(JobToRun job, QueuedPtr qjob = nullptr);   // false when a job is running or it has no steps
    void stop();
    void stop_now();                                      // stop, and wait until every process of the job has ended
    const std::string& job_title() const { return title_; }
    bool stopping() const { return run_ && run_->stopping(); }
    std::string time_left() const { return run_ ? run_->time_left() : ""; }
    JobToRun job_to_run(const jobqueue::Built& b) const;  // a job's steps and what the panel shows of it
    const std::string& job_kind() const { return last_job_.kind; }   // the last job started (the banner's actions)
    const JobToRun& last_job() const { return last_job_; }            // ... its kind and settings (no steps)
    // 'running' or 'waiting' (in the queue): a simulation job (sim_jobs.h) on this run's folder; '' neither
    std::string going(const std::string& run_folder) const;
    // what to do with a finished run, in the banner's place until it is dismissed or another job starts
    void show_next(const QString& text, const std::vector<std::pair<QString, std::function<void()>>>& steps);
    void show_failure(const QString& text);               // what went wrong, there too

    // ---- the queue (the Queue tab): jobs frozen as queued, run one after the other, at once unless it is paused
    void enqueue(const jobqueue::Built& b);
    void pause_queue(bool chosen = true);                 // (the job that runs goes on; chosen: by the user, else by a failure or a stop)
    void resume_queue();
    void counted();                                       // a Pipeline job's snapshots to compute are known: its details again
    void set_queue(std::vector<jobqueue::QueuedJob> q, bool stop_on_fail, bool wait, bool notify);   // (paused while jobs wait)
    const std::vector<QueuedPtr>& queue() const { return queue_; }
    bool queue_running() const { return queue_running_; }            // one of its jobs runs or waits for another program
    bool queue_paused() const { return paused_; }
    QListWidget* queue_list() const { return q_list_; }
    QPlainTextEdit* queue_detail() const { return q_detail_; }
    QWidget* queue_tab() const { return queue_tab_; }
    QPushButton* queue_pause_button() const { return q_pause_; }
    QLineEdit* log_find() const { return find_; }
    bool notify_on() const { return notify_; }         // (the tick in Settings; kept with the queue's options)
    void set_notify(bool on) {
        notify_ = on;
        save_queue();
    }
    int wait_poll_ms = 10000;                                        // how often a waiting queue looks again
    bool running() const { return proc_ != nullptr || static_cast<bool>(run_); }
    bool find_in_log(const QString& text, bool back = false);
    bool next_problem(bool first = false);                // the log's next line that reports a problem (first: the last job's first)

    QTabWidget* results() const { return results_; }
    QPlainTextEdit* log() const { return log_; }
    void show_log();
    QLabel* status() const { return status_; }
    QString status_text() const;                                      // (without its link)
    QLabel* snap_label() const { return snap_label_; }
    QProgressBar* bar() const { return bar_; }
    QLabel* clock() const { return clock_; }
    QFrame* banner() const { return banner_; }
    QLabel* banner_text() const { return banner_text_; }
    QListWidget* checks() const { return checks_; }
    QLabel* estimate() const { return estimate_; }
    QPushButton* run_button() const { return run_btn_; }
    QPushButton* queue_button() const { return queue_btn_; }
    QPushButton* memory_button() const { return mem_btn_; }
    QPushButton* stop_button() const { return stop_btn_; }
    QWidget* command_box() const { return cmd_box_; }
    QLabel* command_title() const { return cmd_title_; }
    QPlainTextEdit* command_view() const { return cmd_view_; }
    QPushButton* export_button() const { return export_btn_; }
    const std::string& last_log_path() const { return last_log_path_; }

    std::function<void()> on_run;                                    // the Run button
    std::function<void()> on_enqueue;                                // Add to queue
    std::function<void()> on_check_memory;                           // Check memory
    std::function<void()> on_copy_commands, on_export;               // the command box's Copy and Export...
    std::function<void(bool)> on_show_commands;                      // ... and Hide
    std::function<void(const jobrun::Finish&)> on_finished;          // after a job's last step
    std::function<void(const std::string&)> on_banner_action;        // a banner button: its action key
    std::function<void(const std::string&)> on_message;              // for the status bar
    std::function<void()> on_state;                                  // a job started or ended (the buttons)
    std::function<void()> on_progress;                               // the running job's texts changed
    std::function<void(const json::array&, const json::object&)> on_save_queue;   // the queue and its options changed
    std::function<std::optional<double>(int64_t)> wait_eta;           // a running binary's ETA (Running now's poll)
    std::function<std::optional<double>(const jobqueue::Built&)> per_snap_estimate;   // earlier runs' pace

private:
    void log_file_changed();                              // last_log_path_ is another one: Open log
    void next_step();
    void start_step(int i);
    void finish_job();
    void apply();
    void show_banner(const std::vector<runlog::Diagnosis>& ds);
    void fill_banner(const QString& text, const std::vector<std::pair<QString, std::function<void()>>>& buttons, bool failure);
    void notify(const std::string& title, const std::string& text);
    QLayout* build_log_buttons();
    QWidget* build_queue_tab();
    void next_queued();
    void skip_queued(const QueuedPtr& q, const std::string& why, bool failed);
    void queue_ended(const std::string& single);          // no job waits any more; single: what to say of the only one
    void say_paused();
    int waiting() const;                                  // jobs that wait for their turn
    void refresh_queue();
    void queue_buttons();
    void show_queued(int row);
    void move_queued(int delta);
    void run_again();                       // the chosen job, failed, stopped or skipped: waiting again
    void remove_queued();
    void clear_finished();
    void jobs_removed();                    // a pause the user did not choose ends once no job waits
    void save_queue();
    int queue_index(const QueuedPtr& q) const;

    std::unique_ptr<jobrun::Run> run_;
    std::string title_;
    QTextCursor job_log_;                  // where the last job's part of the log starts
    QProcess* proc_ = nullptr;
    std::string last_log_path_;
    QListWidget* checks_;
    QWidget* cmd_box_;
    QLabel* cmd_title_;
    QPlainTextEdit* cmd_view_;
    QPushButton* export_btn_;
    QToolButton* open_log_;
    QLabel *estimate_, *status_, *snap_label_, *clock_, *banner_text_, *find_count_;
    QPushButton *run_btn_, *queue_btn_, *mem_btn_, *stop_btn_;
    QProgressBar* bar_;
    QFrame* banner_;
    QHBoxLayout* banner_buttons_;
    QTabWidget* results_;
    QWidget* log_page_;
    QPlainTextEdit* log_;
    QLineEdit* find_;
    QTimer* clock_timer_;
    std::vector<QueuedPtr> queue_;
    QueuedPtr current_job_;
    JobToRun last_job_{.kind = "grids"};
    bool queue_running_ = false, paused_ = false, pause_chosen_ = false;
    std::vector<QueuedPtr> ran_;           // the jobs since the queue began
    QTimer* queue_timer_;                  // when the queue looks again
    QWidget* queue_tab_;
    QListWidget* q_list_;
    QPlainTextEdit* q_detail_;
    QPushButton *q_pause_, *q_up_, *q_down_, *q_again_, *q_remove_, *q_clear_;
    QCheckBox *q_stop_on_fail_, *q_wait_;
    bool notify_ = true;
};

// a process and every process under it, the process first (stopping: deepest first, so walk it backwards)
std::vector<int64_t> process_tree(int64_t pid);

// a log that is read at its end stays there as lines come in and its height changes; one that is scrolled up stays put
void follow_end(QPlainTextEdit* log);

}  // namespace lamina::app
