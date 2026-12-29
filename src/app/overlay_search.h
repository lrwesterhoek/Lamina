// The overlays' searches ('lamina voids --json', 'lamina critical') away from the window's thread: a thread of their
// own looks at the memory and at the runs going, asks whether the result is on disk already, runs the search, reads
// its answer and makes the overlay's structure of it. The window hears of the end only, and stops a search by raising
// its flag: the next one starts once the program stopped has gone, so two never hold their memory together.
#pragma once
#include <QObject>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "overlay_finds.h"

class QWidget;

namespace lamina::app {

class OverlaySearcher : public QObject {
public:
    explicit OverlaySearcher(QObject* parent) : QObject(parent) {}
    ~OverlaySearcher() override;                               // stops the search running, and does not wait for its memory
    void start(std::shared_ptr<OverlaySearch> s);              // after the ones before it
    std::function<void(const std::shared_ptr<OverlaySearch>&)> ended;      // on the window's thread; not for one stopped

private:
    void loop();
    void run(OverlaySearch& s);
    bool gone(const OverlaySearch& s) const { return s.stop || quit_; }
    std::optional<int> run_program(const OverlaySearch& s, const std::vector<std::string>& argv, std::string& out,
                                   const std::function<void(const std::string& line)>& said, double most_s);
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<OverlaySearch>> asked_;
    std::atomic<bool> quit_{false};
    std::thread th_;
};

// 'This needs about 12 GB and 8.4 GB is free'
std::string needs_text(double need_gb, double free_gb);
MemoryNow memory_now_with_runs();
// whether need_gb fits: with 4 GB to spare beside a run and for work ahead
bool memory_fits(std::optional<double> need_gb, const MemoryNow& now, bool ahead = false);
// the person is asked whether to start all the same (confirm, default a dialog): '' to go on, else why it is not started
std::string memory_question(QWidget* owner, const std::string& title, std::optional<double> need_gb, const MemoryNow& now,
                            const std::function<bool(const std::string&, const std::string&)>& confirm);
}  // namespace lamina::app
