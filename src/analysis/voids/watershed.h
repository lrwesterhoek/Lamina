// The watershed basins of a smoothed periodic density contrast, one a void, and the tree that joins them.
//   basins: every cell flows to the lowest of its 26 neighbours until a minimum (Platen, van de Weygaert & Jones 2007, at a
//           fixed smoothing length).
//   tree:   the density raised like water in a landscape. Two pools meet at the lowest pass between them, the point with the
//           lowest highest density on any way from one to the other; there the pool with the shallower minimum becomes
//           part of the deeper one (the elder rule of 0-dimensional persistence). A basin's pass is thus the least dense way
//           out of its void to a deeper one, and what had joined it before then lies inside it. This is the hierarchy of
//           ZOBOV (Neyrinck 2008) and VIDE (Lavaux & Wandelt 2012): a void's parent is the smallest one that holds all of
//           its basins and at least one more, named after its deepest minimum. Where several pools meet at one cell, each
//           becomes part of the deepest of them.
// The pass between two basins is the lowest over every pair of touching cells, one in each, of the higher of the two; the
// passes taken in order of height join the basins (Kruskal), the same tree as from flooding cell by cell. Equal values are
// told apart by the cell's index, so every tree is decided and none depends on the number of threads.
#pragma once
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "../base/grid.h"

namespace lamina {

struct Basins {
    int64_t n = 0;                       // cells per axis
    std::vector<int32_t> label;          // of every cell
    std::vector<int64_t> cell;           // the minimum of each basin (flat, ascending)
    std::vector<float> delta;            // the smoothed contrast there
    std::vector<int64_t> cells;          // cells of each basin
    Grid<float> field;                   // the smoothed contrast
    size_t size() const { return cell.size(); }
};

// The basins of a cubic periodic grid (kept in the result as its field), smoothed by a Fourier transform: a value that is
// no number has then spread to every cell, and is refused.
Basins find_basins(Grid<float>&& d);

// The tree of the basins, a row each. The deepest basin of the box has no pass: parent, across, beside and pass -1, order the last.
struct BasinTree {
    std::vector<int32_t> parent;         // the deeper void it becomes part of
    // the basin on the pass's other side (in the parent, not always the parent itself): the pass's own where that is on
    // the other side, else the first of those that touch it there
    std::vector<int32_t> across;
    // ... and the one on its own side: the void itself, or one that had become part of it before
    std::vector<int32_t> beside;
    std::vector<int64_t> pass;           // the pass's cell (flat)
    std::vector<int32_t> neighbours;     // basins that touch it (its own cells, not those inside it)
    std::vector<int32_t> order;          // the basins by the height of their pass, lowest first
    size_t size() const { return parent.size(); }
};
BasinTree join_basins(const Basins& b);

// Sums over a (void, basin) or other pair of counts kept sparse: keys with a value each, combined by Op
template <class V, class Op>
class PairMap {
public:
    PairMap() : key_(1024, kEmpty), val_(1024) {}
    void add(uint64_t key, V v) {
        size_t at = find(key);
        if (key_[at] == kEmpty) {
            if (2 * (used_ + 1) > key_.size()) {
                grow();
                at = find(key);
            }
            key_[at] = key, val_[at] = v;
            used_++;
        } else Op{}(val_[at], v);
    }
    template <class F>
    void each(F f) const {
        for (size_t i = 0; i < key_.size(); i++)
            if (key_[i] != kEmpty) f(key_[i], val_[i]);
    }
    size_t size() const { return used_; }

private:
    static constexpr uint64_t kEmpty = std::numeric_limits<uint64_t>::max();
    size_t find(uint64_t key) const {
        const size_t mask = key_.size() - 1;
        size_t at = size_t((key * 0x9E3779B97F4A7C15ull) >> 20) & mask;
        while (key_[at] != kEmpty && key_[at] != key) at = (at + 1) & mask;
        return at;
    }
    void grow() {
        PairMap big;
        big.key_.assign(2 * key_.size(), kEmpty);
        big.val_.assign(2 * key_.size(), V{});
        each([&](uint64_t k, V v) {
            const size_t at = big.find(k);
            big.key_[at] = k, big.val_[at] = v;
        });
        key_.swap(big.key_);
        val_.swap(big.val_);
    }
    std::vector<uint64_t> key_;
    std::vector<V> val_;
    size_t used_ = 0;
};
struct Added {
    void operator()(int64_t& to, int64_t v) const { to += v; }
};
struct Lowest {
    template <class V>
    void operator()(V& to, const V& v) const { to = v < to ? v : to; }
};
using PairCounts = PairMap<int64_t, Added>;

}  // namespace lamina
