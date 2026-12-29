// Work done ahead of the person, in the quiet: see quiet_work.h.
#include "quiet_work.h"

#include <algorithm>
#include <cstdlib>
#include <exception>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../analysis/base/cancel.h"
#include "../analysis/explore/work_turns.h"
#include "../env_knobs.h"

namespace lamina::app {

QuietWork& QuietWork::app() {
    static QuietWork& w = *new QuietWork;
    return w;
}

QuietWork::QuietWork() = default;

QuietWork::~QuietWork() {
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
        stop_job_ = true;
        jobs_.clear();
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void QuietWork::want(const std::string& owner, std::vector<Job> jobs, int rank, std::chrono::milliseconds rest) {
    static const bool none = Env::flag("LAMINA_NO_QUIET_WORK");
    if (none) return;
    {
        std::lock_guard<std::mutex> l(m_);
        if (stop_) return;
        jobs_.remove_if([&](const Owned& o) { return o.owner == owner; });
        const auto at = std::find_if(jobs_.begin(), jobs_.end(), [&](const Owned& o) { return o.rank > rank; });
        bool on = false;
        for (Job& j : jobs) {
            if (running_ && running_owner_ == owner && running_key_ == j.key && !stop_job_) {
                on = true;                               // (being made)
                continue;
            }
            jobs_.insert(at, Owned{owner, rank, rest, std::move(j)});
        }
        // (one that goes on beside the maps asked for goes on while its owner has none to ask for, too)
        if (running_ && running_owner_ == owner && !on && !(running_goes_on_ && jobs.empty())) stop_job_ = true, dropped_ = true;
        if (jobs_.empty()) {
            cv_.notify_all();
            return;
        }
        if (!started_) {
            started_ = true;
            th_ = std::thread([this] { run(); });
        }
    }
    cv_.notify_all();
}

void QuietWork::touched() {
    std::lock_guard<std::mutex> l(m_);
    last_ = std::chrono::steady_clock::now();
    if (running_ && !running_goes_on_) stop_job_ = true;
}

void QuietWork::hold(bool on) {
    {
        std::lock_guard<std::mutex> l(m_);
        held_ = on;
        if (held_ && running_) stop_job_ = true;
    }
    cv_.notify_all();
}

void QuietWork::clear() {
    {
        std::lock_guard<std::mutex> l(m_);
        jobs_.clear();
        if (running_) stop_job_ = true, dropped_ = true;
    }
    cv_.notify_all();
}

bool QuietWork::idle() const {
    std::lock_guard<std::mutex> l(m_);
    return jobs_.empty() && !running_;
}

std::vector<std::string> QuietWork::made() const {
    std::lock_guard<std::mutex> l(m_);
    return {made_.begin(), made_.end()};
}

bool QuietWork::wait_idle(int ms) const {
    std::unique_lock<std::mutex> l(m_);
    return cv_.wait_for(l, std::chrono::milliseconds(ms), [this] { return jobs_.empty() && !running_; });
}

void QuietWork::run() {
    const lamina::explore::BackgroundWork background;    // (its passes let the maps being made go first)
#ifdef _OPENMP
    const int asked = int(Env::integer("LAMINA_QUIET_THREADS", 0)), most = asked > 0 ? asked : std::min(kThreads, omp_get_num_procs() / 2);
    omp_set_num_threads(std::max(1, most));              // (this thread's own parallel regions only)
#endif
    for (;;) {
        Owned o;
        {
            std::unique_lock<std::mutex> l(m_);
            auto next = jobs_.end();
            for (;;) {
                if (stop_) return;
                if (jobs_.empty() || held_) {
                    cv_.wait(l);
                    continue;
                }
                const auto rested = std::chrono::steady_clock::now() - last_;
                next = std::find_if(jobs_.begin(), jobs_.end(), [&](const Owned& x) { return x.rest <= rested; });
                if (next != jobs_.end()) break;
                const auto soonest = std::min_element(jobs_.begin(), jobs_.end(), [](const Owned& a, const Owned& b) { return a.rest < b.rest; });
                cv_.wait_until(l, last_ + soonest->rest);
            }
            o = std::move(*next);
            jobs_.erase(next);
            running_ = true, running_goes_on_ = o.job.goes_on, dropped_ = false;
            running_owner_ = o.owner, running_key_ = o.job.key;
            stop_job_ = false;
        }
        try {
            const lamina::CancelScope scope(&stop_job_);
            o.job.run(stop_job_);
        } catch (const std::exception&) {                // (a grid that cannot be read, a pass cancelled)
        }
        {
            std::lock_guard<std::mutex> l(m_);
            running_ = false;
            if (!stop_job_) {
                done_++;
                made_.push_back(o.owner + ":" + o.job.key);
                if (made_.size() > 200) made_.pop_front();
            } else if (!dropped_ && !stop_) {            // (stopped for the person's own work: again after it, unless
                const bool again = std::none_of(jobs_.begin(), jobs_.end(), [&](const Owned& x) {      // asked anew)
                    return x.owner == o.owner && x.job.key == o.job.key;
                });
                if (again) {
                    const auto at = std::find_if(jobs_.begin(), jobs_.end(), [&](const Owned& x) { return x.rank >= o.rank; });
                    jobs_.insert(at, std::move(o));
                }
            }
        }
        cv_.notify_all();
    }
}

}  // namespace lamina::app
