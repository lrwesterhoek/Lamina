// What the tree solver's trees share, the CPU's (treepm.cc) and the GPU's (treepm_gpu_tree.cc): the particles' order
// along a Morton curve, the top of an octree over it, and the subtrees below that top, each built by one thread.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace lamina::treepm {

constexpr int kKeyBits = 21;          // Morton key bits per axis

inline uint64_t spread(uint64_t v) {   // 21 bits, two zeros between each
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffull;
    v = (v | v << 16) & 0x1f0000ff0000ffull;
    v = (v | v << 8) & 0x100f00f00f00f00full;
    v = (v | v << 4) & 0x10c30c30c30c30c3ull;
    v = (v | v << 2) & 0x1249249249249249ull;
    return v;
}
inline uint32_t cell_of(double v, double scale) { return uint32_t(std::min<uint64_t>(uint64_t(v * scale), (1u << kKeyBits) - 1)); }   // v >= 0
inline uint64_t key_of(const uint32_t* cell) { return spread(cell[0]) << 2 | spread(cell[1]) << 1 | spread(cell[2]); }

inline int digit(uint64_t k, int level) { return int((k >> (3 * (kKeyBits - 1 - level))) & 7); }
inline int shared_levels(uint64_t a, uint64_t b) {   // how often the box is halved to the smallest cell with both keys
    const uint64_t differ = a ^ b;
    int d = 0;
    while (d < kKeyBits && !(differ >> (3 * (kKeyBits - 1 - d)))) ++d;
    return d;
}

// (key, index) pairs sorted by the key's lowest 'bits' bits: least significant digit first, stable, the same at any
// number of threads. key2 and idx2: room for as many.
void radix_sort(uint64_t* key, uint32_t* idx, uint64_t* key2, uint32_t* idx2, size_t n, int bits, int threads);

// The top of the tree: nodes in depth-first order, each with nodes below it (top) or a subtree of up to 'most' particles
struct Item {
    uint32_t lo, hi;      // its particles
    int level, depth;     // they share the key's first 'level' digits; the nodes above it
    bool top;
    size_t end;           // the item after this one's descendants
};
std::vector<Item> top_of_tree(const std::vector<uint64_t>& key, size_t most);

// a subtree, and the groups found in it
struct Builder {
    struct Range {        // a node: its particles, the node after its descendants
        uint32_t first, count, skip;
        bool leaf;
    };
    const uint64_t* key;
    int leaf, group;      // particles in a leaf, in a group (0: no groups)
    std::vector<Range> nodes;
    std::vector<std::pair<uint32_t, uint32_t>> groups;

    // the ends of the octants of [lo, hi) at 'level', skipping levels at which all particles share one
    static int split(const uint64_t* key, uint32_t lo, uint32_t hi, int level, uint32_t* end);
    void add(uint32_t lo, uint32_t hi, int level, bool in_group);
};

}  // namespace lamina::treepm
