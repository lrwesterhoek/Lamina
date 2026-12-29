// The connected pieces of a set of cells of a periodic grid (n^3, cells that share a face), held as the set's runs along z:
// a few bytes a run instead of a label for every cell of the grid.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <omp.h>

namespace lamina {

class CellPieces {
public:
    // in(cell): is the cell (index in C order) in the set? Called on many threads.
    template <class In>
    CellPieces(int64_t n, In&& in) : n_(n), first_(size_t(n * n + 1), 0) {
        if (n >= 65536) throw std::runtime_error("connected pieces need a grid below 65536 cells a side");
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n * n; r++) {
            int64_t runs = 0;
            each_run(r * n, in, [&](int64_t, int64_t) { runs++; });
            first_[size_t(r + 1)] = runs;
        }
        for (size_t r = 0; r < size_t(n * n); r++) first_[r + 1] += first_[r];
        const int64_t runs = first_.back();
        if (runs >= int64_t(UINT32_MAX)) throw std::runtime_error("too many separate runs of cells for the connected pieces");
        lo_.resize(size_t(runs)), last_.resize(size_t(runs)), root_.resize(size_t(runs));
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n * n; r++) {
            int64_t at = first_[size_t(r)];
            each_run(r * n, in, [&](int64_t a, int64_t b) {
                lo_[size_t(at)] = uint16_t(a), last_[size_t(at)] = uint16_t(b), root_[size_t(at)] = uint32_t(at), at++;
            });
        }
        // slabs of layers on their own, then the faces between them. A run points to an earlier one, so a piece's root is
        // its first run whatever the slabs were.
        const int64_t slabs = std::min<int64_t>(omp_get_max_threads(), n);
#pragma omp parallel for schedule(static, 1)
        for (int64_t s = 0; s < slabs; s++)
            for (int64_t i = n * s / slabs, end = n * (s + 1) / slabs; i < end; i++) {
                for (int64_t j = 0; j < n; j++) {
                    const int64_t r = i * n + j;
                    const int64_t a = first_[size_t(r)], b = first_[size_t(r + 1)] - 1;
                    if (b > a && lo_[size_t(a)] == 0 && last_[size_t(b)] == n - 1) join(uint32_t(a), uint32_t(b));
                    join_rows(r, i * n + (j + 1) % n);
                    if (i + 1 < end) join_rows(r, r + n);
                }
            }
        for (int64_t s = 0; s < slabs; s++) {
            const int64_t i = n * (s + 1) / slabs - 1;
            for (int64_t j = 0; j < n; j++) join_rows(i * n + j, (i + 1) % n * n + j);
        }
        for (size_t k = 0; k < root_.size(); k++) root_[k] = root_[root_[k]];
    }

    int64_t runs() const { return int64_t(root_.size()); }
    // the run a piece is known by: its first
    uint32_t root(int64_t run) const { return root_[size_t(run)]; }
    // body(run, first cell, cells) of every run, on many threads
    template <class Body>
    void each(Body&& body) const {
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n_ * n_; r++)
            for (int64_t k = first_[size_t(r)]; k < first_[size_t(r + 1)]; k++)
                body(k, r * n_ + lo_[size_t(k)], int64_t(last_[size_t(k)]) - lo_[size_t(k)] + 1);
    }
    // the sum over a piece's cells of 'value' (run, first cell, cells -> the run's own sum), at its root
    template <class Value>
    std::vector<double> sums(Value&& value) const {
        std::vector<double> own(root_.size()), all(root_.size(), 0.);
        each([&](int64_t k, int64_t cell, int64_t cells) { own[size_t(k)] = value(cell, cells); });
        for (size_t k = 0; k < own.size(); k++) all[root_[k]] += own[k];
        return all;
    }

private:
    template <class In, class Run>
    void each_run(int64_t row, In& in, Run&& run) const {
        for (int64_t z = 0; z < n_; z++) {
            if (!in(row + z)) continue;
            const int64_t from = z;
            while (z + 1 < n_ && in(row + z + 1)) z++;
            run(from, z);
        }
    }
    uint32_t find(uint32_t a) {
        while (root_[a] != a) a = root_[a] = root_[root_[a]];
        return a;
    }
    void join(uint32_t a, uint32_t b) {
        a = find(a), b = find(b);
        if (a != b) root_[std::max(a, b)] = std::min(a, b);
    }
    // the runs of two rows that share a face somewhere
    void join_rows(int64_t r, int64_t q) {
        int64_t a = first_[size_t(r)], b = first_[size_t(q)];
        const int64_t a_end = first_[size_t(r + 1)], b_end = first_[size_t(q + 1)];
        while (a < a_end && b < b_end) {
            if (lo_[size_t(a)] <= last_[size_t(b)] && lo_[size_t(b)] <= last_[size_t(a)]) join(uint32_t(a), uint32_t(b));
            if (last_[size_t(a)] < last_[size_t(b)]) a++;
            else b++;
        }
    }

    int64_t n_;
    std::vector<int64_t> first_;             // of each row (x, y): its first run
    std::vector<uint16_t> lo_, last_;        // a run's first and last z
    std::vector<uint32_t> root_;
};

}  // namespace lamina
