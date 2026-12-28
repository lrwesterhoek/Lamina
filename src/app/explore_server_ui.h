// The Explore tab's tessellation server (tests/reference/gui/explore_server.py ServerWorker + ServerMixin): the Zoom tab's
// Tessellation group, closed until it is needed (the output's snapshot and initial conditions, one line on the tessellation
// and one button: Build / Load / Unload / Cancel, none where a click on the map or a zoom loads it by itself) and the query server on its own thread, which answers a click on
// the map (the streams at that point) and point values over a dragged region (the point zoom, choice 34).
// The window never says 'server': it says what is loaded, the tessellation.
#pragma once
#include <QObject>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../analysis/explore_server.h"
#include "looks.h"

class QFormLayout;
class QLabel;
class QPushButton;
class QTimer;
class QToolButton;
class QVBoxLayout;
class QWidget;

namespace lamina::app {

class Collapsible;
class ElidedLabel;

class ServerPanel : public QObject {
public:
    // the Tessellation group goes on 'page'; 'repo' where the DTFE binaries are, 'data_root' the data folder (the ICs)
    ServerPanel(QVBoxLayout* page, QWidget* owner, std::string repo, std::function<std::string()> data_root);
    ~ServerPanel() override;

    // the output shown: the group redrawn, once its files are looked at (on a thread of their own: a disk may have to wake)
    void set_output(std::shared_ptr<const explore::OutputSet> o);
    void refresh();                          // ... again: its tessellation may have been made elsewhere
    bool looking() const { return looking_; }
    bool came_at_hand() const { return came_; }          // ... the last look found it built, the one before did not
    // The person heads for point values here: a tessellation that lies ready in files, takes next to no memory and needs no
    // question is loaded 'ms' from now, unseen, for the click or the zoom that asks for it. It goes with the output, a
    // run's start or short memory (drop_ahead), and never takes the place of the one loaded
    void load_ahead(int ms);
    void drop_ahead();
    bool ahead() const { return ahead_ != nullptr; }
    bool checking() const { return checking_ != nullptr; }        // what a load takes is being found, its question not asked yet
    std::string phase() const;               // 'starting', 'running' or 'stopped'
    bool running_for(const explore::OutputSet* o) const;
    // 'then()' once output o's tessellation is loaded: at once when it is, after the load when it is loading or can load
    // without asking (built already, or a small snapshot: the load starts here); false when it must be built first.
    // 'otherwise': it was not started after all (a question answered with No). 'look_again': one that is not built is looked
    // at once more first, where nobody asks again when 'looked' finds it built since
    bool load_then(std::shared_ptr<const explore::OutputSet> o, std::function<void()> then, std::function<void()> otherwise = {},
                   bool look_again = false);
    // why 'o' has no tessellation to answer from ('' when Build would make one)
    std::string why_not(const explore::OutputSet& o);
    // the button that gets o's tessellation, where a click or a zoom waits for it (Snapshot…, ICs…, Build, Load, or
    // Cancel while one is made), and the file that is not found ('' none); 'press' does what the button of the output
    // shown says, with the group's own questions
    struct Remedy {
        std::string button, missing;
    };
    Remedy remedy(const explore::OutputSet& o);
    // ... that file alone, as the last look at the output shown has it: '' as long as one is under way ('looked' says when)
    std::string seen_missing(const explore::OutputSet& o) const;
    void press(std::function<void()> then = {});         // (once its files are looked at again)
    bool has(const explore::OutputSet* o) const;         // o's tessellation is loaded, or on its way
    // what its button does first where nothing loads by itself: "build" or "load"
    std::string to_do(const explore::OutputSet& o);
    bool at_hand(const explore::OutputSet& o);            // loaded, or loaded without asking (tess_quick)
    void open_group();                       // the group is needed: its files or its button
    void need();                             // ... where the output shown does not load its tessellation by itself
    int n_partitions() const;                // the loaded tessellation's split (an exact zoom reuses its cache); 0: none
    // what an exact zoom of o takes from here: its files and folders, and the loaded tessellation's split
    explore::PlanOptions plan_options(const std::shared_ptr<const explore::OutputSet>& o) const { return plan_finder(o)(); }
    std::function<explore::PlanOptions()> plan_finder(std::shared_ptr<const explore::OutputSet> o) const;    // ... found on any thread
    // the snapshot and the initial conditions chosen by hand for the output shown, and the ones chosen for 'o' ('' none)
    void set_snapshot(const std::string& path);
    void set_ics(const std::string& path);
    std::pair<std::string, std::string> chosen(const explore::OutputSet& o) const;
    // the initial conditions of these, with the choices of now, to be asked on another thread
    std::function<std::string(const explore::OutputSet&)> ics_finder() const;
    // the files chosen by hand and the disks builds went to, in the next session again
    boost::json::object state() const;
    void restore_state(const boost::json::object& d);
    void cancel_load();                      // a build or a load going ends (nothing when none is)
    std::string state_text() const;
    std::string button_text() const;                     // '' while it has no button
    bool group_open() const;
    std::string snapshot_path() const;                   // the Snapshot row's file ('' not found), the Initial conditions row
    std::string ics_text() const { return ics_text_; }
    QWidget* widget(const std::string& name) const;   // tests: snapshot, ics, button, state, group

    // requests to the loaded tessellation (answers on this thread; 'what' in the line of one that failed). Points go before
    // everything that waits, and between two parts of a point zoom going on; of one 'what' the last ones asked for are answered
    void query(std::vector<double> x, std::function<void(std::shared_ptr<PointFields>)> answered, const std::string& what = "Click");
    // point values over a region: 'done' with the fields, or 'fail' with its one-line reason ('cancelled' after the
    // returned flag was set); the requests are answered one after the other, each with its own flag. 'coarse': a first
    // picture of a large region, some time before
    std::shared_ptr<std::atomic<bool>> point_zoom(explore::PointZoomPlan plan,
                                                  std::function<void(uint64_t, uint64_t)> progress,
                                                  std::function<void(std::shared_ptr<explore::ZoomFields>)> done,
                                                  std::function<void(const std::string&)> fail,
                                                  std::function<void(std::shared_ptr<explore::ZoomFields>)> coarse = {});
    const std::string& note() const { return note_; }    // why the last load did not happen ('' none)

    std::function<void(const std::string&)> status;
    std::function<void(const std::string&)> failed;     // a request or a load failed (its one-line reason)
    std::function<void()> started;           // a load finished
    std::function<void()> stopped;           // unloaded (or its process ended)
    std::function<void()> not_started;       // its question was answered with No
    std::function<void()> looked;            // the files of the output shown are looked at
    std::function<void()> files_changed;     // the output shown has another snapshot or other ICs, chosen by hand
    std::function<void()> on_load_start;     // a load starts (point zooms from an earlier load are dropped)
    std::function<void()> progressed;        // state_text() says how far a load is

private:
    // what a plan depends on besides the output: the folders, and the files chosen by hand
    struct Choice {
        std::string repo, data_root;
        std::map<std::string, std::string> snapshots, ics, moved;
        explore::TessFolders folders;
    };
    // An output's tessellation as the disk has it ('missed': not all of it, a file that only the window's thread may open)
    struct Look {
        std::shared_ptr<const explore::OutputSet> o;
        explore::ServerPlan plan;
        TessState tess;
        bool quick = false, missed = false;  // quick: loads without a question
        std::string ics, line;               // the Initial conditions row, the group's line
    };
    // ... and what loading or building it takes
    struct Check {
        Look look;
        explore::Takes takes;
        bool builds = false, moved = false, no_room = false, small = false;     // small: next to no memory, and no run goes on
        double need_bytes = 0;
    };
    // one loaded before it is asked for, by a thread of its own
    struct Ahead {
        std::shared_ptr<const explore::OutputSet> o;
        explore::ServerPlan plan;
        TessState tess;
        std::string log;
        std::atomic<int> pid{-1};
        std::atomic<bool> stopped{false};
        std::unique_ptr<QueryServer> est;    // (the thread's until it is joined)
        std::thread thread;
        void stop();
        ~Ahead();
    };
    Choice choice() const;
    static std::pair<std::string, std::string> chosen_of(const explore::OutputSet& o, const Choice& c);
    // the settings' folders, or the roomier disk an earlier build of this snapshot went to
    static explore::TessFolders folders_of(const std::string& snapshot, const Choice& c);
    static explore::ServerPlan plan_of(const explore::OutputSet& o, const Choice& c);
    static Look look_at(std::shared_ptr<const explore::OutputSet> o, const Choice& c);
    static Check check_of(std::shared_ptr<const explore::OutputSet> o, const Choice& c);
    static void weigh(Check& k, const Choice& c);         // ... all but its look
    void off_window(std::function<void()> job);           // on the files' thread, one after the other
    const Look& known(const explore::OutputSet& o);      // the last look, waited for while one is under way
    void look_now();
    void once_looked(std::function<void()> then);         // now, or when the look under way at the output shown is there
    void seen();
    void show();                             // the group as the last look has it
    explore::ServerPlan plan(const explore::OutputSet& o) const { return plan_of(o, choice()); }
    std::pair<std::string, std::string> files(const explore::OutputSet& o) const;   // the snapshot and ICs it is read from
    void rechosen(const std::pair<std::string, std::string>& had);
    void start(bool confirm);
    void checked(Check c, bool confirm);
    void begin(std::shared_ptr<const explore::OutputSet> o, const explore::ServerPlan& p, const TessState& st,
               std::shared_ptr<Ahead> ahead = nullptr);
    void begin_ahead(const Check& c);
    void button();
    void unload();
    void say(const std::string& text);       // the group's line, also beside its title while it is closed
    void set_note(const std::string& text);
    void poll_build();
    void on_started(const std::string& info);
    void on_failed_start(const std::string& full);
    void on_cancelled_start();
    void cancelled_for(const std::string& root);
    void on_request_failed(const std::string& what, const std::string& msg, bool exited,
                           const std::function<void(const std::string&)>& fail = nullptr);
    void post(std::function<void()> job);
    void loop();
    void answer_points();
    void release();
    void choose_snapshot();
    void choose_ics();
    static bool same(const explore::OutputSet* a, const explore::OutputSet* b);

    QWidget* owner_;
    std::string repo_;
    std::function<std::string()> data_root_;
    ElidedLabel *snapshot_ = nullptr, *ics_ = nullptr;
    QFormLayout* form_ = nullptr;
    Collapsible* group_ = nullptr;
    QWidget* ics_row_ = nullptr;
    QToolButton* ics_btn_ = nullptr;
    QLabel* state_ = nullptr;
    QPushButton* btn_ = nullptr;
    QTimer* build_timer_ = nullptr;

    std::shared_ptr<const explore::OutputSet> current_, server_output_;
    std::shared_ptr<const explore::OutputSet> checking_;      // its load is asked for, what it takes being found
    uint64_t check_no_ = 0, ahead_no_ = 0;
    std::optional<Look> look_, aside_;                        // aside_: of another output, asked for by the way
    bool looking_ = false, came_ = false, pressed_ = false;
    Looks looks_;
    std::vector<std::pair<std::shared_ptr<const explore::OutputSet>, std::function<void()>>> after_look_;
    std::shared_ptr<Ahead> ahead_, taking_;                   // taking_: the one that the load going on takes
    QTimer* ahead_timer_ = nullptr;
    std::string zoomed_;                                      // the output last evaluated on (its root)
    std::pair<std::string, std::string> server_files_;        // the snapshot and ICs the server's tessellation is of
    // chosen by hand (files_key, ics_key); and snapshot -> the folder on another disk its build went to
    std::map<std::string, std::string> snapshots_, ics_by_, moved_;
    bool starting_ = false, running_ = false, build_ready_ = false;
    std::string info_, ics_text_, log_path_, note_, note_for_, server_cache_;
    std::chrono::steady_clock::time_point build_t0_;
    struct Waits {
        std::shared_ptr<const explore::OutputSet> o;
        std::function<void()> then, otherwise;
    };
    std::vector<Waits> after_load_;
    std::atomic<int> parts_{0};

    // the server's own thread: it alone touches est_
    std::unique_ptr<QueryServer> est_;
    std::thread thread_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> jobs_;
    std::vector<std::pair<std::string, std::function<void()>>> points_;       // asked for by whom, answered before the jobs
    bool stop_ = false;
    std::atomic<int> spawn_pid_{-1}, server_pid_{-1};
    std::atomic<bool> start_cancelled_{false};    // Cancel during a build/load: its SIGKILL is not a failure
    std::atomic<bool> zoom_cancel_{false}, shut_{false};

    // the files' thread: looks and checks
    std::thread files_thread_;
    std::mutex files_m_;
    std::condition_variable files_cv_;
    std::deque<std::function<void()>> files_jobs_;
    bool files_stop_ = false;
};

}  // namespace lamina::app
