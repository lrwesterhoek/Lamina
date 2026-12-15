// A dense grid in C order (axis 0 slowest), as the programs write them: 3D (n, n, n) or 2D (n, n, 1).
#pragma once
#include <cstdint>
#include <vector>

namespace lamina {

template <class T>
struct Grid {
    int dim = 3;
    int64_t n0 = 0, n1 = 0, n2 = 0;   // a 2D grid has n2 = 1
    std::vector<T> v;

    Grid() = default;
    Grid(int d, int64_t a, int64_t b, int64_t c) : dim(d), n0(a), n1(b), n2(c), v(size_t(a * b * c)) {}
    int64_t size() const { return n0 * n1 * n2; }
    int64_t idx(int64_t i, int64_t j, int64_t k) const { return (i * n1 + j) * n2 + k; }
    T& operator()(int64_t i, int64_t j, int64_t k) { return v[size_t(idx(i, j, k))]; }
    const T& operator()(int64_t i, int64_t j, int64_t k) const { return v[size_t(idx(i, j, k))]; }
    int64_t extent(int axis) const { return axis == 0 ? n0 : axis == 1 ? n1 : n2; }
    void release() { std::vector<T>().swap(v); }
};

// A periodic (n, n, n, 3) grid of vectors (the velocity in km/s), C order with the component last.
struct VecGrid {
    int64_t n = 0;
    std::vector<float> v;
    const float* at(int64_t i, int64_t j, int64_t k) const { return &v[size_t(((i * n + j) * n + k) * 3)]; }
    void release() { std::vector<float>().swap(v); }
};

}  // namespace lamina
