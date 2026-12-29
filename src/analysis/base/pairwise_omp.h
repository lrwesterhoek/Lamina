// numpy's pairwise sum (numpy_ops.h) with its upper levels on parallel tasks: the same tree of additions, so the same sum.
#pragma once
#include <cstdint>

namespace lamina {

// pairwise_sum's sum of get(0 .. n-1)
template <class S, class F>
S pairwise_of(const F& get, int64_t at, int64_t n, int depth) {
    if (n < 8) {
        S r = 0;
        for (int64_t i = 0; i < n; i++) r += get(at + i);
        return r;
    }
    if (n <= 128) {
        S r[8];
        for (int j = 0; j < 8; j++) r[j] = get(at + j);
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += get(at + i + j);
        S res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += get(at + i);
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    if (depth <= 0) return pairwise_of<S>(get, at, n2, 0) + pairwise_of<S>(get, at + n2, n - n2, 0);
    S a = 0, b = 0;
#pragma omp task shared(a)
    a = pairwise_of<S>(get, at, n2, depth - 1);
    b = pairwise_of<S>(get, at + n2, n - n2, depth - 1);
#pragma omp taskwait
    return a + b;
}

template <class S, class F>
S pairwise_parallel(const F& get, int64_t n) {
    S out = 0;
#pragma omp parallel
#pragma omp single
    out = pairwise_of<S>(get, 0, n, 6);
    return out;
}

}  // namespace lamina
