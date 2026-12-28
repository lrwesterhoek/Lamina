// Many reads at a time, more than there are cores: a disk answers short ones side by side.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "cancel.h"

namespace lamina {

// body(i) for i in [0, n), begun in their order, on up to 'threads' threads of their own (the caller among them). They
// work under the caller's CancelScope, which the bodies ask; the first exception thrown is rethrown here
template <class F>
void side_by_side(int64_t n, int threads, const F& body) {
    std::atomic<int64_t> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr err;
    std::mutex m;
    const std::atomic<bool>* const flag = cancel_flag();
    auto work = [&] {
        const CancelScope scope(flag);
        try {
            for (int64_t i; !failed.load() && (i = next.fetch_add(1)) < n;) body(i);
        } catch (...) {
            std::lock_guard<std::mutex> l(m);
            if (!err) err = std::current_exception();
            failed.store(true);
        }
    };
    std::vector<std::thread> ts;
    for (int64_t t = 1; t < std::min<int64_t>(threads, n); t++) ts.emplace_back(work);
    work();
    for (auto& t : ts) t.join();
    if (err) std::rethrow_exception(err);
}

}  // namespace lamina
