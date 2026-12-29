// Work that nobody waits for any more: while a CancelScope lives on a thread, the reads and passes that thread makes
// (maps, whole grids, cubes smoothed in 3D, flow lines, volumes) stop soon after its flag is raised, with Cancelled.
// What a pass had not finished is kept nowhere. A pass asks stop_if_cancelled() between its slabs or chunks (some
// milliseconds of work each). Inside an OpenMP region nothing may be thrown: take cancel_flag() before the region, let
// its threads skip what is left once is_cancelled(flag), and call stop_if_cancelled() after it.
#pragma once
#include <atomic>
#include <stdexcept>

namespace lamina {

// (flow lines, volumes and whole-grid loads throw a kind of their own, all of them this one)
struct Cancelled : std::runtime_error {
    explicit Cancelled(const char* why = "cancelled") : std::runtime_error(why) {}
};

inline const std::atomic<bool>*& cancel_flag_here() {
    static thread_local const std::atomic<bool>* flag = nullptr;
    return flag;
}
// the calling thread's flag (null: its work is never cancelled)
inline const std::atomic<bool>* cancel_flag() { return cancel_flag_here(); }
inline bool is_cancelled(const std::atomic<bool>* flag) { return flag && flag->load(std::memory_order_relaxed); }
inline void stop_if_cancelled() {
    if (is_cancelled(cancel_flag())) throw Cancelled();
}

class CancelScope {
public:
    explicit CancelScope(const std::atomic<bool>* flag) : before_(cancel_flag_here()) { cancel_flag_here() = flag; }
    ~CancelScope() { cancel_flag_here() = before_; }
    CancelScope(const CancelScope&) = delete;
    CancelScope& operator=(const CancelScope&) = delete;

private:
    const std::atomic<bool>* before_;
};

}  // namespace lamina
