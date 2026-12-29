// What a coarse copy ('lamina coarse') and a fast-read copy ('lamina bricks', bricks.h) of a grid hold, block by block: one source for
// lamina, which makes them from the grid files, and for the programs, which make them from the planes of a run ('--coarse-copies',
// '--fast-read-copies': ../grid_copies.h). Free of lamina's other code and of the programs'. Its object is compiled without fused
// products everywhere, so that both give the same bytes.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

namespace lamina {

// The coarse copies of one grid of n^3 cells, 'ncomp' values of 'item' bytes each (float32 or float64), under one of the rules of
// tool_coarse.cc: "mean", "or", "mass", "mass-den", "mass-vel", "gas-mass"
struct CoarseRule {
    std::string mode;
    int64_t n = 0, ncomp = 1;
    int item = 4;
    std::vector<int> levels;                    // cells a side: the finest first, each a divisor of the one before (and of n)

    int64_t planes() const { return n / levels.back(); }    // the x-planes of the grid that make whole planes of every copy, ...
    int64_t row_blocks() const { return levels.back(); }    // ... in this many blocks of rows, each on its own
    int64_t layers(size_t level) const { return planes() / (n / levels[level]); }          // planes of a copy from them
    size_t layer_bytes(size_t level) const { return size_t(int64_t(levels[level]) * levels[level] * ncomp * item); }
    bool needs_density() const { return mode != "mean" && mode != "or"; }                    // ('gas-mass': the gas's)
    bool needs_velocity() const { return mode == "mass"; }
};

// Row blocks [first, last) of every copy, from planes() x-planes of the grid (each a pointer to its n^2 cells), of the density and of
// the velocity where the rule needs them: out[level] is that copy's layers(level) planes, one after the other
void coarse_rows(const CoarseRule& rule, int64_t first, int64_t last, const void* const* grid, const void* const* density,
                 const void* const* velocity, void* const* out);

// '[levels]' as chains for CoarseRule::levels: the finest first, each level in the first chain whose last one it divides
std::vector<std::vector<int>> coarse_chains(std::vector<int> levels);

// The bricks of a grid (bricks.h): 'cells' cells of its x-plane, from cell 'from' of the plane on, into a row of bricks (all with the
// same bx: nb^2 bricks of B^3 cells), of which the plane is number 'lx'. 'cb': bytes of a cell
inline void brick_cells(void* const row, const void* const cells_in, int64_t const n, int64_t const cb, int64_t const B, int64_t const lx,
                        int64_t from, int64_t cells) {
    const int64_t nb = (n + B - 1) / B, B3 = B * B * B;
    const unsigned char* src = static_cast<const unsigned char*>(cells_in);
    unsigned char* const out = static_cast<unsigned char*>(row);
    while (cells > 0) {
        const int64_t y = from / n, z = from % n, bz = z / B, lz = z - bz * B, by = y / B, ly = y - by * B;
        const int64_t len = std::min(std::min(cells, n - z), B - lz);
        std::memcpy(out + (((by * nb + bz) * B3) + (lx * B + ly) * B + lz) * cb, src, size_t(len * cb));
        src += len * cb;
        from += len;
        cells -= len;
    }
}

}  // namespace lamina
