// The numbers 0 .. n - 1 in the order of an integer key, by a counting sort shared out over the threads. Stable, so the
// order is the same at any thread count.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include <omp.h>

namespace lamina {

// 'start' (nkey + 1): where each key's numbers begin in 'order', ascending within a key. key(i): 0 .. nkey - 1, or
// negative to leave i out. put(at, i) takes number i at place 'at' of the order (e.g. to carry its position along).
template <class Start, class Key, class Resize, class Put>
void counting_order(int64_t n, int64_t nkey, std::vector<Start>& start, Key key, Resize resize, Put put) {
    // a histogram a thread: worth it while they are small beside the numbers themselves
    const int nt = int(std::clamp<int64_t>(n / std::max<int64_t>(1, 4 * nkey), 1, omp_get_max_threads()));
    std::vector<Start> count(size_t(nt) * size_t(nkey), Start(0));
    start.assign(size_t(nkey) + 1, Start(0));
    auto block = [&](int t) { return n / nt * t + std::min<int64_t>(t, n % nt); };
#pragma omp parallel for schedule(static, 1) num_threads(nt)
    for (int t = 0; t < nt; t++) {
        Start* c = count.data() + size_t(t) * size_t(nkey);
        for (int64_t i = block(t); i < block(t + 1); i++)
            if (const int64_t k = key(i); k >= 0) c[k]++;
    }
    Start sum = 0;
    for (int64_t k = 0; k < nkey; k++) {
        start[size_t(k)] = sum;
        for (int t = 0; t < nt; t++) {
            Start& c = count[size_t(t) * size_t(nkey) + size_t(k)];
            const Start here = c;
            c = sum;
            sum = Start(sum + here);
        }
    }
    start[size_t(nkey)] = sum;
    resize(int64_t(sum));
#pragma omp parallel for schedule(static, 1) num_threads(nt)
    for (int t = 0; t < nt; t++) {
        Start* at = count.data() + size_t(t) * size_t(nkey);
        for (int64_t i = block(t); i < block(t + 1); i++)
            if (const int64_t k = key(i); k >= 0) put(int64_t(at[k]++), i);
    }
}

}  // namespace lamina
