// Memory given back on a thread of its own. To free gigabytes takes tenths of a second (page by page they go back to the
// system), and neither the window nor another thread that wants the cache's lock should wait for that. A cache hands what
// it lets go of to free_later(); a run, which plans by the memory that is free at its start, waits for when_freed().
// macOS keeps freed large blocks as the app's own for reuse, which makes the next maps faster: they go back to the system
// only where give_memory_back() asks for it.
#pragma once
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif

namespace lamina {

class FreeLater {
public:
    static FreeLater& here() {
        static FreeLater& f = *new FreeLater;       // (never destroyed: its thread may still be at work when the app ends)
        return f;
    }
    void add(std::function<void()> free) {
        std::unique_lock<std::mutex> l(lock_);
        todo_.push_back(std::move(free));
        if (busy_) return;
        busy_ = true;
        try {
            std::thread([this] { work(); }).detach();
        } catch (const std::system_error&) {        // (no thread to be had)
            l.unlock();
            work();
        }
    }
    // what is freed goes back to the system once all that was handed over is free (glibc: the heaps of the threads that are
    // done too, 0.4 GB after a void search)
    void give_back([[maybe_unused]] bool heaps) {
#ifdef __APPLE__
        add([] { malloc_zone_pressure_relief(nullptr, 0); });
#elif defined(__GLIBC__)
        if (heaps) add([] { malloc_trim(0); });
#endif
    }
    // then() once all that was handed over is free: now, when it is, else on this thread of its own
    void when_done(std::function<void()> then) {
        {
            std::lock_guard<std::mutex> l(lock_);
            if (busy_) {
                then_.push_back(std::move(then));
                return;
            }
        }
        then();
    }
    bool busy() {
        std::lock_guard<std::mutex> l(lock_);
        return busy_;
    }

private:
    void work() {
        std::unique_lock<std::mutex> l(lock_);
        while (!todo_.empty()) {
            std::function<void()> free = std::move(todo_.front());
            todo_.pop_front();
            l.unlock();
            free();
            free = nullptr;
            l.lock();
        }
        busy_ = false;
        const auto then = std::exchange(then_, {});
        l.unlock();
        for (const auto& f : then) f();
    }

    std::mutex lock_;
    std::deque<std::function<void()>> todo_;
    std::vector<std::function<void()>> then_;
    bool busy_ = false;
};

template <class T>
bool holds_something(const T& t) {
    if constexpr (requires { t.empty(); }) return !t.empty();
    else return true;
}
// what these caches (containers, shared pointers) hold; they are empty after it
template <class... T>
void free_later(T&... held) {
    if (!(holds_something(held) || ...)) return;
    auto gone = std::make_shared<std::tuple<T...>>(std::exchange(held, T{})...);
    FreeLater::here().add([gone = std::move(gone)]() mutable { gone.reset(); });      // (the last hold on it)
}
inline void give_memory_back(bool heaps = true) { FreeLater::here().give_back(heaps); }
inline void when_freed(std::function<void()> then) { FreeLater::here().when_done(std::move(then)); }
inline bool freeing() { return FreeLater::here().busy(); }

}  // namespace lamina
