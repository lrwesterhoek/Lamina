// The coarse copies' sums (copy_kernels.h). Every cell of a copy adds its cells of the grid in the grid's order (plane, row, column), and
// a coarser copy's the cells of the finer one: the bytes depend neither on the threads nor on how the planes come.
#include "copy_kernels.h"

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace lamina {

namespace {

constexpr int kTi[6] = {0, 0, 0, 1, 1, 2}, kTj[6] = {0, 1, 2, 1, 2, 2};   // the (i, j) of a tensor's components: xx xy xz yy yz zz

// one block of rows of a level: 'side' cells a row of it, 'm' rows and planes of it
struct Sums {
    std::vector<double> y;
    int64_t side = 0, m = 0, width = 0;
    double* row(int64_t p, int64_t r) { return y.data() + (p * m + r) * side * width; }
    void start(int64_t s, int64_t k, int64_t w) {
        side = s, m = k, width = w;
        y.assign(size_t(k * k * s * w), 0.0);
    }
};

// Calls add(finer cell, coarser cell) over a level's block from the one before, in order
template <typename Add>
void from_finer(Sums& x, Sums& y, const Add& add) {
    const int64_t g = x.side / y.side;
    for (int64_t p = 0; p < x.m; p++)
        for (int64_t r = 0; r < x.m; r++) {
            const double* X = x.row(p, r);
            double* Y = y.row(p / g, r / g);
            for (int64_t c = 0; c < y.side; c++, Y += y.width)
                for (int64_t i = 0; i < g; i++, X += x.width) add(X, Y);
        }
}

template <typename T>
struct Planes {
    const void* const* p;
    int64_t row0, n, nc;
    const T* row(int64_t plane, int64_t r) const { return static_cast<const T*>(p[plane]) + (row0 + r) * n * nc; }
};

// NC: the values a cell, 0 where they are only known here
template <typename T, int NC>
void mean_fine(const Planes<T>& a, int64_t f, Sums& y) {
    const int64_t nc = NC ? NC : a.nc, g = a.n / y.side;
    for (int64_t p = 0; p < f; p++)
        for (int64_t r = 0; r < f; r++) {
            const T* x = a.row(p, r);
            double* Y = y.row(p / g, r / g);
            for (int64_t c = 0; c < y.side; c++, Y += nc)
                for (int64_t i = 0; i < g; i++, x += nc)
                    for (int64_t q = 0; q < nc; q++) Y[q] += double(x[q]);
        }
}

// numpy's astype(int64): toward zero (a NaN as the minimum int64, as on arm64/x86)
inline int64_t flags_of(double v) { return std::isfinite(v) ? int64_t(v) : std::numeric_limits<int64_t>::min(); }

template <typename T>
void put(void* const out, int64_t at, const double* o, int64_t count) {
    T* to = static_cast<T*>(out) + at;
    for (int64_t i = 0; i < count; i++) to[i] = T(o[i]);
}

template <typename T>
void rows(const CoarseRule& R, int64_t first, int64_t last, const void* const* grid, const void* const* density,
          const void* const* velocity, void* const* out) {
    const int64_t n = R.n, nc = R.ncomp, f = R.planes();
    const bool bits = R.mode == "or", mean = R.mode == "mean", flow = R.mode == "mass-vel";
    const bool tensor = nc == 6;
    const int64_t scatter = tensor ? 6 : 1;                  // its components
    const int64_t P0 = 4 + scatter;                          // (mass: M, V[3], W[scatter], the plain sums)
    const int64_t width = bits || mean ? nc : flow ? 1 + 2 * nc : 4 + scatter + nc;
    std::vector<Sums> level(R.levels.size());
    std::vector<std::vector<int64_t>> flags(bits ? R.levels.size() : 0);
    std::vector<double> o;
    for (int64_t block = first; block < last; block++) {
        const Planes<T> a{grid, block * f, n, nc}, d{density, block * f, n, 1}, v{velocity, block * f, n, 3};
        for (size_t li = 0; li < R.levels.size(); li++) {
            Sums& y = level[li];
            const int64_t side = R.levels[li], m = R.layers(li), g = li ? level[li - 1].side / side : n / side;
            y.start(side, m, width);
            const int64_t cells = m * m * side;
            const double blk = double((n / side) * (n / side) * (n / side));
            const double* result = nullptr;                  // the copy's values, cell by cell
            if (mean) {
                if (li) {
                    from_finer(level[li - 1], y, [nc](const double* X, double* Y) {
                        for (int64_t q = 0; q < nc; q++) Y[q] += X[q];
                    });
                } else if (nc == 1) mean_fine<T, 1>(a, f, y);
                else if (nc == 3) mean_fine<T, 3>(a, f, y);
                else if (nc == 5) mean_fine<T, 5>(a, f, y);
                else if (nc == 9) mean_fine<T, 9>(a, f, y);
                else mean_fine<T, 0>(a, f, y);
                o.resize(y.y.size());
                for (size_t i = 0; i < o.size(); i++) o[i] = y.y[i] / blk;
                result = o.data();
            } else if (bits) {
                std::vector<int64_t>& w = flags[li];
                w.assign(size_t(cells * nc), 0);
                const int64_t from = li ? level[li - 1].m : f, across = li ? level[li - 1].side : n;
                for (int64_t p = 0; p < from; p++)
                    for (int64_t r = 0; r < from; r++) {
                        const T* x = li ? nullptr : a.row(p, r);
                        const double* X = li ? level[li - 1].row(p, r) : nullptr;
                        int64_t* W = w.data() + ((p / g) * m + r / g) * side * nc;
                        for (int64_t c = 0; c < across; c++)
                            for (int64_t q = 0; q < nc; q++)
                                W[(c / g) * nc + q] |= flags_of(li ? X[c * nc + q] : double(x[c * nc + q]));
                    }
                for (size_t i = 0; i < w.size(); i++) y.y[i] = double(w[i]);
                result = y.y.data();
            } else if (flow) {                               // per cell M, sum rho v, the plain sums of v
                if (li) {
                    from_finer(level[li - 1], y, [width](const double* X, double* Y) {
                        for (int64_t q = 0; q < width; q++) Y[q] += X[q];
                    });
                } else {
                    for (int64_t p = 0; p < f; p++)
                        for (int64_t r = 0; r < f; r++) {
                            const T *x = a.row(p, r), *D = d.row(p, r);
                            double* Y = y.row(p / g, r / g);
                            for (int64_t c = 0; c < side; c++, Y += width)
                                for (int64_t i = 0; i < g; i++, x += nc, D++) {
                                    const double r0 = double(*D);
                                    const double rho = std::isfinite(r0) && r0 > 0 ? r0 : 0.0;   // no negative mass
                                    Y[0] += rho;
                                    for (int64_t q = 0; q < nc; q++) {
                                        Y[1 + q] += rho * double(x[q]);
                                        Y[1 + nc + q] += double(x[q]);
                                    }
                                }
                        }
                }
                o.resize(size_t(cells * nc));
                for (int64_t i = 0; i < cells; i++) {
                    const double* Y = &y.y[size_t(i * width)];
                    for (int64_t q = 0; q < nc; q++) o[size_t(i * nc + q)] = Y[0] > 0 ? Y[1 + q] / Y[0] : Y[1 + nc + q] / blk;
                }
                result = o.data();
            } else {                                         // mass: per cell M, V[3], W (scatter about V, sigma^2 included),
                                                             // then the plain sums of sigma^2 (for a block that holds no mass)
                // pass 1: M, the plain sums and the density-weighted velocity of each block
                if (li) {
                    from_finer(level[li - 1], y, [P0, nc](const double* X, double* Y) {
                        Y[0] += X[0];
                        for (int q = 0; q < 3; q++) Y[1 + q] += X[0] * X[1 + q];
                        for (int64_t q = 0; q < nc; q++) Y[P0 + q] += X[P0 + q];
                    });
                } else {
                    for (int64_t p = 0; p < f; p++)
                        for (int64_t r = 0; r < f; r++) {
                            const T *x = a.row(p, r), *D = d.row(p, r), *V = velocity ? v.row(p, r) : nullptr;
                            double* Y = y.row(p / g, r / g);
                            for (int64_t c = 0; c < side; c++, Y += width)
                                for (int64_t i = 0; i < g; i++, x += nc, D++) {
                                    const double rho = double(*D);
                                    Y[0] += rho;
                                    if (V) {
                                        for (int q = 0; q < 3; q++) Y[1 + q] += rho * double(V[q]);
                                        V += 3;
                                    }
                                    for (int64_t q = 0; q < nc; q++) Y[P0 + q] += double(x[q]);
                                }
                        }
                }
                for (int64_t i = 0; i < cells; i++) {
                    double* Y = &y.y[size_t(i * width)];
                    for (int q = 0; q < 3; q++) Y[1 + q] = Y[0] > 0 ? Y[1 + q] / Y[0] : 0.0;
                }
                // pass 2: the scatter about it, the cells' own dispersion (or the finer blocks' scatter) included
                auto add = [tensor, scatter](double* Y, double w, const double* dv, const double* own) {
                    for (int64_t t = 0; t < scatter; t++) {
                        const double spread = tensor ? dv[kTi[t]] * dv[kTj[t]] : dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
                        Y[4 + t] += own[t] + w * spread;
                    }
                };
                if (li) {
                    from_finer(level[li - 1], y, [&add](const double* X, double* Y) {
                        double dv[3];
                        for (int q = 0; q < 3; q++) dv[q] = X[1 + q] - Y[1 + q];
                        add(Y, X[0], dv, X + 4);
                    });
                } else {
                    for (int64_t p = 0; p < f; p++)
                        for (int64_t r = 0; r < f; r++) {
                            const T *x = a.row(p, r), *D = d.row(p, r), *V = velocity ? v.row(p, r) : nullptr;
                            double* Y = y.row(p / g, r / g);
                            for (int64_t c = 0; c < side; c++, Y += width)
                                for (int64_t i = 0; i < g; i++, x += nc, D++) {
                                    double dv[3] = {0, 0, 0}, own[6];
                                    const double w = double(*D);
                                    if (V) {
                                        for (int q = 0; q < 3; q++) dv[q] = double(V[q]) - Y[1 + q];
                                        V += 3;
                                    }
                                    for (int64_t t = 0; t < scatter; t++) own[t] = w * double(x[t]);
                                    add(Y, w, dv, own);
                                }
                        }
                }
                o.resize(size_t(cells * nc));
                for (int64_t i = 0; i < cells; i++) {
                    const double* Y = &y.y[size_t(i * width)];
                    for (int64_t t = 0; t < nc; t++) {
                        double val;
                        if (Y[0] > 0) {
                            val = Y[4 + t] / Y[0];
                            if (!tensor || kTi[t] == kTj[t]) val = std::max(val, 0.0);
                        } else {
                            val = Y[P0 + t] / blk;
                        }
                        o[size_t(i * nc + t)] = val;
                    }
                }
                result = o.data();
            }
            for (int64_t p = 0; p < m; p++)
                for (int64_t r = 0; r < m; r++)
                    put<T>(out[li], ((p * side + block * m + r) * side) * nc, result + (p * m + r) * side * nc, side * nc);
        }
    }
}

}  // namespace

void coarse_rows(const CoarseRule& rule, int64_t first, int64_t last, const void* const* grid, const void* const* density,
                 const void* const* velocity, void* const* out) {
    if (rule.item == 4) rows<float>(rule, first, last, grid, density, velocity, out);
    else rows<double>(rule, first, last, grid, density, velocity, out);
}

std::vector<std::vector<int>> coarse_chains(std::vector<int> levels) {
    std::sort(levels.begin(), levels.end(), std::greater<int>());
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
    std::vector<std::vector<int>> chains;
    for (int lv : levels) {
        auto fits = std::find_if(chains.begin(), chains.end(), [lv](const std::vector<int>& c) { return c.back() % lv == 0; });
        if (fits != chains.end()) fits->push_back(lv);
        else chains.push_back({lv});
    }
    return chains;
}

}  // namespace lamina
