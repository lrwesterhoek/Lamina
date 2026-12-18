// The Explore tab's tessellation server (tests/reference/gui/explore_server.py ServerWorker + ServerMixin): the Zoom tab's
// Source group (the output's snapshot and initial conditions, the folder the tessellation is kept in, one line on it and
// one button: Build tessellation / Load / Unload / Cancel) and the query server on its own thread, which answers a
// click on the map (the streams at that point) and point values over a dragged region (the point zoom, choice 34).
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

class QLabel;
class QLineEdit;
class QPushButton;
class QTimer;
class QToolButton;
class QVBoxLayout;
class QWidget;

namespace lamina::app {

class ElidedLabel;

class ServerPanel : public QObject {
public:
    // the Source group goes on 'page'; 'repo' where the DTFE binaries are, 'data_root' the data folder (the ICs)
    ServerPanel(QVBoxLayout* page, QWidget* owner, std::string repo, std::function<std::string()> data_root);
    ~ServerPanel() override;

    void set_output(std::shared_ptr<const explore::OutputSet> o);   // the output shown: the Source group redrawn
    std::string phase() const;               // 'starting', 'running' or 'stopped'
    bool running_for(const explore::OutputSet* o) const;
    // 'then()' once output o's tessellation is loaded: at once when it is, after the load when it is loading or can load
    // without asking (built already, or a small snapshot: the load starts here); false when it must be built first
    bool load_then(std::shared_ptr<const explore::OutputSet> o, std::function<void()> then);
    // why 'o' has no tessellation to answer from ('' when Build tessellation would make one)
    std::string why_not(const explore::OutputSet& o);
    int n_partitions() const;                // the loaded tessellation's split (an exact zoom reuses its cache); 0: none
    // the tessellation folder this panel uses for output o: the loaded one's, else the folder typed there or the
    // roomier disk a load moved it to ('' = the default beside the data, which an exact zoom finds the same way)
    std::string cache_dir_for(const explore::OutputSet& o) const;
    std::string state_text() const;
    std::string button_text() const;
    QWidget* widget(const std::string& name) const;   // tests: snapshot, ics, cache, button, state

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
    std::function<void()> on_load_start;     // a load starts (point zooms from an earlier load are dropped)
    std::function<bool(const std::string&, const std::string&)> confirm_heavy;   // beside a DTFE run (title, text)
    std::function<bool(const std::string&)> confirm_build;   // a split build's question (default a dialog)

private:
    explore::ServerPlan plan(const explore::OutputSet& o) const;
    TessState tess(const explore::ServerPlan& p);
    void start(bool confirm);
    void button();
    void refresh();
    void set_note(const std::string& text);
    void poll_build();
    void on_started(const std::string& info);
    void on_failed_start(const std::string& full);
    void on_cancelled_start();
    void on_request_failed(const std::string& what, const std::string& msg, bool exited,
                           const std::function<void(const std::string&)>& fail = nullptr);
    void post(std::function<void()> job);
    void loop();
    void choose_snapshot();
    void choose_ics();
    void browse_cache();
    static bool same(const explore::OutputSet* a, const explore::OutputSet* b);

    QWidget* owner_;
    std::string repo_;
    std::function<std::string()> data_root_;
    ElidedLabel *snapshot_ = nullptr, *ics_ = nullptr;
    QWidget* ics_row_ = nullptr;
    QToolButton* ics_btn_ = nullptr;
    QLineEdit* cache_ = nullptr;
    QLabel* state_ = nullptr;
    QPushButton* btn_ = nullptr;
    QTimer* build_timer_ = nullptr;

    std::shared_ptr<const explore::OutputSet> current_, server_output_;
    std::map<std::string, std::string> snapshots_, ics_by_;   // chosen by hand: output root -> snapshot; sim -> ICs
    bool cache_user_set_ = false, starting_ = false, running_ = false, build_ready_ = false, flat_ = false;
    std::string info_, log_path_, note_, note_for_, server_cache_;
    std::chrono::steady_clock::time_point build_t0_;
    std::vector<std::pair<std::shared_ptr<const explore::OutputSet>, std::function<void()>>> after_load_;
    std::map<std::string, TessState> tess_memo_;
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
