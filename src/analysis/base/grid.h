// A dense grid in C order (axis 0 slowest), as the programs write them: 3D (n, n, n) or 2D (n, n, 1).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina {

using Cell = std::array<int64_t, 3>;     // a cell's place along the axes

// Where a grid's cells lie: cubic cells of cell_mpc, the region's lower corner at lo_mpc.
struct Frame {
    int dim = 3;
    int64_t n = 0;
    double cell_mpc = 1.0;
    std::array<double, 3> lo_mpc{0, 0, 0};
    bool periodic = true;
    double box_mpc() const { return cell_mpc * double(n); }
};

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

// v := n zeros, the memory mapped by every thread: a vector's own fill maps a large grid's pages on one, which takes
// longer than reading the grid.
template <class T>
void large_zeros(std::vector<T>& v, int64_t n) {
    std::vector<T>().swap(v);
    v.reserve(static_cast<size_t>(n));
    volatile char* const p = reinterpret_cast<volatile char*>(v.data());
    const int64_t bytes = n * int64_t(sizeof(T));
#pragma omp parallel for schedule(static) if (bytes > (int64_t(1) << 26))
    for (int64_t at = 0; at < bytes; at += 4096) p[at] = 0;
    v.resize(static_cast<size_t>(n));
}
template <class T>
Grid<T> large_grid(int dim, int64_t n0, int64_t n1, int64_t n2) {
    Grid<T> g;
    g.dim = dim, g.n0 = n0, g.n1 = n1, g.n2 = n2;
    large_zeros(g.v, g.size());
    return g;
}

// A periodic (n, n, n, 3) grid of vectors (the velocity in km/s), C order with the component last.
struct VecGrid {
    int64_t n = 0;
    std::vector<float> v;
    const float* at(int64_t i, int64_t j, int64_t k) const { return &v[size_t(((i * n + j) * n + k) * 3)]; }
    void release() { std::vector<float>().swap(v); }
};

// The extrema of one field: cells, the field's value there, and a radius where the kind has one (cells).
struct Extrema {
    std::string field, kind;          // e.g. "potential", "maxima"
    std::vector<Cell> coords;
    std::vector<float> values;
    std::vector<float> radius_cells;  // empty where the kind has no radius
};

}  // namespace lamina
