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

    void set_output(std::shared_ptr<const explore::OutputSet> o);   // the output shown: the group redrawn
    void refresh();                          // ... again: its tessellation may have been made elsewhere
    std::string phase() const;               // 'starting', 'running' or 'stopped'
    bool running_for(const explore::OutputSet* o) const;
    // 'then()' once output o's tessellation is loaded: at once when it is, after the load when it is loading or can load
    // without asking (built already, or a small snapshot: the load starts here); false when it must be built first
    bool load_then(std::shared_ptr<const explore::OutputSet> o, std::function<void()> then);
    // why 'o' has no tessellation to answer from ('' when Build would make one)
    std::string why_not(const explore::OutputSet& o);
    // the button that gets o's tessellation, where a click or a zoom waits for it (Snapshot…, ICs…, Build, Load, or
    // Cancel while one is made), and the file that is not found ('' none); 'press' does what the button of the output
    // shown says, with the group's own questions
    struct Remedy {
        std::string button, missing;
    };
    Remedy remedy(const explore::OutputSet& o) const;
    void press();
    bool has(const explore::OutputSet* o) const;         // o's tessellation is loaded, or on its way
    // what its button does first where nothing loads by itself: "build" or "load"
    std::string to_do(const explore::OutputSet& o) const;
    void open_group();                       // the group is needed: its files or its button
    void need();                             // ... where the output shown does not load its tessellation by itself
    int n_partitions() const;                // the loaded tessellation's split (an exact zoom reuses its cache); 0: none
    // what an exact zoom of o takes from here: its files and folders, and the loaded tessellation's split
    explore::PlanOptions plan_options(const explore::OutputSet& o) const;
    // the snapshot and the initial conditions chosen by hand for the output shown, and the ones chosen for 'o' ('' none)
    void set_snapshot(const std::string& path);
    void set_ics(const std::string& path);
    std::pair<std::string, std::string> chosen(const explore::OutputSet& o) const;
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

    // requests to the loaded tessellation (answers on this thread)
    void query(std::vector<double> x, std::function<void(std::shared_ptr<PointFields>)> answered);
    // point values over a region: 'done' with the fields, or 'fail' with its one-line reason ('cancelled' after the
    // returned flag was set); the requests are answered one after the other, each with its own flag
    std::shared_ptr<std::atomic<bool>> point_zoom(explore::PointZoomPlan plan,
                                                  std::function<void(uint64_t, uint64_t)> progress,
                                                  std::function<void(std::shared_ptr<explore::ZoomFields>)> done,
                                                  std::function<void(const std::string&)> fail);
    const std::string& note() const { return note_; }    // why the last load did not happen ('' none)

    std::function<void(const std::string&)> status;
    std::function<void(const std::string&)> failed;     // a request or a load failed (its one-line reason)
    std::function<void()> started;           // a load finished
    std::function<void()> stopped;           // unloaded (or its process ended)
    std::function<void()> files_changed;     // the output shown has another snapshot or other ICs, chosen by hand
    std::function<void()> on_load_start;     // a load starts (point zooms from an earlier load are dropped)
    std::function<void()> progressed;        // state_text() says how far a load is

private:
    explore::ServerPlan plan(const explore::OutputSet& o) const;
    std::pair<std::string, std::string> files(const explore::OutputSet& o) const;   // the snapshot and ICs it is read from
    // the settings' folders, or the roomier disk an earlier build of this snapshot went to
    explore::TessFolders folders_for(const std::string& snapshot) const;
    void rechosen(const std::pair<std::string, std::string>& had);
    void start(bool confirm);
    void button();
    void unload();
    void say(const std::string& text);       // the group's line, also beside its title while it is closed
    void set_note(const std::string& text);
    void poll_build();
    void on_started(const std::string& info);
    void on_failed_start(const std::string& full);
    void on_cancelled_start();
    void on_request_failed(const std::string& what, const std::string& msg, bool exited,
                           const std::function<void(const std::string&)>& fail = nullptr);
    void post(std::function<void()> job);
    void loop();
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
    std::pair<std::string, std::string> server_files_;        // the snapshot and ICs the server's tessellation is of
    // chosen by hand (files_key, ics_key); and snapshot -> the folder on another disk its build went to
    std::map<std::string, std::string> snapshots_, ics_by_, moved_;
    bool starting_ = false, running_ = false, build_ready_ = false;
    std::string info_, ics_text_, log_path_, note_, note_for_, server_cache_;
    std::chrono::steady_clock::time_point build_t0_;
    std::vector<std::pair<std::shared_ptr<const explore::OutputSet>, std::function<void()>>> after_load_;
    std::atomic<int> parts_{0};

    // the server's own thread: it alone touches est_
    std::unique_ptr<QueryServer> est_;
    std::thread thread_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> jobs_;
    bool stop_ = false;
    std::atomic<int> spawn_pid_{-1}, server_pid_{-1};
    std::atomic<bool> start_cancelled_{false};    // Cancel during a build/load: its SIGKILL is not a failure
    std::atomic<bool> zoom_cancel_{false}, shut_{false};
};

}  // namespace lamina::app
