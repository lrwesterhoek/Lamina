// A thread of its own for jobs that read or compute, one at a time, and what each of them made handed over on the thread that
// asked. A job that nobody waits for any more is given up: one that waits is dropped, one being made stops at its next look
// (cancel.h), and what was made of it meanwhile is not handed over. (No Qt here: tests/app_parts_check.cpp.)
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "../analysis/base/cancel.h"

namespace lamina::app {

template <class Job, class Made>
class Worker {
public:
    using Make = std::function<Made(const Job&, const std::atomic<bool>& halt)>;    // on the worker's thread; one that throws made Made{}
    using Take = std::function<void(const Job&, Made&)>;                           // on the asking thread
    using Post = std::function<void(std::function<void()>)>;                       // calls a function there, soon
    Worker(Post post, Make make, Take take) : post_(std::move(post)), make_(std::move(make)), take_(std::make_shared<const Take>(std::move(take))) {}
    ~Worker() {
        give_up();
        {
            std::lock_guard<std::mutex> l(s_->m);
            s_->end = true;
        }
        s_->cv.notify_all();
        if (th_.joinable()) th_.join();
    }
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    void next(Job j) {                                      // after those that wait
        {
            std::lock_guard<std::mutex> l(s_->m);
            s_->waiting.push_back(std::make_shared<Entry>(std::move(j)));
        }
        if (!th_.joinable()) th_ = std::thread([this] { run(); });
        s_->cv.notify_all();
    }
    void only(Job j) {                                      // the newest job alone
        give_up();
        next(std::move(j));
    }
    // the jobs that 'stays' does not want are given up; it is told whether one was begun (is being made, or on its way back)
    template <class Stays>
    void turn(const Stays& stays) {
        std::deque<std::shared_ptr<Entry>> gone;            // (freed without the lock)
        std::lock_guard<std::mutex> l(s_->m);
        for (const auto& e : s_->begun)
            if (!stays(e->job, true)) e->halt = true;
        const auto at = std::stable_partition(s_->waiting.begin(), s_->waiting.end(), [&](const auto& e) { return stays(e->job, false); });
        std::move(at, s_->waiting.end(), std::back_inserter(gone));
        s_->waiting.erase(at, s_->waiting.end());
    }
    void give_up() { turn([](const Job&, bool) { return false; }); }
    // is there a job that waits or was begun, of those that 'is' says
    template <class Is>
    bool any(const Is& is) const {
        std::lock_guard<std::mutex> l(s_->m);
        const auto one = [&](const auto& e) { return !e->halt && is(e->job); };
        return std::any_of(s_->waiting.begin(), s_->waiting.end(), one) || std::any_of(s_->begun.begin(), s_->begun.end(), one);
    }
    bool any() const { return any([](const Job&) { return true; }); }

private:
    struct Entry {
        explicit Entry(Job j) : job(std::move(j)) {}
        const Job job;
        std::atomic<bool> halt{false};
    };
    struct State {                                          // (shared with what is on its way back: it may outlive the worker)
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::shared_ptr<Entry>> waiting, begun;
        bool end = false;
        void over(const std::shared_ptr<Entry>& e) {
            std::lock_guard<std::mutex> l(m);
            begun.erase(std::find(begun.begin(), begun.end(), e));
        }
    };
    void run() {
        for (;;) {
            std::shared_ptr<Entry> e;
            {
                std::unique_lock<std::mutex> l(s_->m);
                s_->cv.wait(l, [this] { return s_->end || !s_->waiting.empty(); });
                if (s_->end) return;
                e = std::move(s_->waiting.front());
                s_->waiting.pop_front();
                s_->begun.push_back(e);
            }
            auto made = std::make_shared<Made>();
            try {
                const CancelScope scope(&e->halt);
                *made = make_(e->job, e->halt);
            } catch (const std::exception&) {
            }
            post_([s = s_, take = take_, e, made] {
                s->over(e);
                if (!e->halt) (*take)(e->job, *made);
            });
        }
    }
    const std::shared_ptr<State> s_ = std::make_shared<State>();
    const Post post_;
    const Make make_;
    const std::shared_ptr<const Take> take_;
    std::thread th_;
};

}  // namespace lamina::app
