// The tree solver's GPU side (treepm.h): a tree of its own, laid out for metal/treepm.metal, and what goes to and fro.
//
// The kernels see the particles' places as integers, the tree level by level with a node's children side by side (so
// that a walk takes them eight at a time, and a level's moments follow from the one below it), and the particles that
// want a force in groups of up to 32 neighbours, one for each thread of a SIMD-group.
//
// The tree has its own order of the particles (order_), so that it can change between two whole builds without moving
// the solver's arrays: where many forces were made since, in the clusters, the blocks (subtrees) are sorted and built
// again together, with the particles that went from one to another.
//
// Most steps are those of few particles in the clusters' centres, and the tree's force ends at rcut. So a block's particles
// are moved only when one of them wants a force, or a particle within that reach does; the others wait, with their nodes,
// and catch up later in one move (their momenta do not change before a force of their own).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "treepm_gpu.h"
#include "treepm_tree.h"

namespace lamina {

class TreePm;

// All of it throws when the GPU gives up; the solver then goes on without.
class GpuTree {
public:
    GpuTree(std::unique_ptr<GravityGpu> gpu, const GravParams& constants, double box, int leaf);
    const GravityGpu& gpu() const { return *gpu_; }

    void build(TreePm& s, const std::vector<uint64_t>& key);         // the whole tree; s: sorted by its keys
    void push(TreePm& s, int first_bin, const float* kick, double dr);
    void gather(TreePm& s);                                          // all particles moved up to now
    void refit(TreePm& s);                                           // their owner changed them
    // before the forces of the particles of bin >= first_bin: moves those that matter to them, and builds the blocks that
    // need it again; returns their particles
    size_t renew(TreePm& s, int first_bin, double after);
    void moments(const TreePm& s);                                   // of all nodes, when anything changed: started
    void begin_forces(const TreePm& s, int first_bin);               // started
    void end_forces(TreePm& s);                                      // done, and in s.as
    int finish(int first_bin, const std::function<int(const uint32_t*, size_t, size_t)>& f);

private:
    static constexpr int kLevels = treepm::kKeyBits + 2;
    using Counts = std::array<uint32_t, size_t(kLevels) + 1>;
    struct Block {                                     // beside an item: its cell, and a subtree's nodes
        uint64_t cell = 0;                             // the first key in it
        uint32_t corner[3] = {0, 0, 0};                // its corner, in cells of the finest level
        double since = 0.;                             // forces a particle since it was built
        double at = 0.;                                // the drift (way_) its particles have made
        double middle[3] = {0., 0., 0.}, half[3] = {0., 0., 0.};   // the box around them there
        double fastest = 0.;                           // at most this |p|
        int bin = 0;                                   // their largest bin
        bool placed = false;                           // the GPU has them there, at the block's range now
        std::vector<treepm::Builder::Range> nodes;     // particles from the item's first on
        Counts deep{};                                 // nodes on each level
    };
    void make_block(size_t k, const uint64_t* key);
    template <class F> void each_block(const F& f);                      // f(k) for each with particles, threads side by side
    GravParticle seen(const double* x, float m) const;
    void look(TreePm& s, size_t k, double drift);                    // its particles: x += p drift, their box, speed and bin
    void move(TreePm& s, size_t k);                                  // up to now
    std::vector<uint32_t> near(int first_bin) const;                 // blocks that matter to the forces of these bins
    void mend(TreePm& s, const std::vector<uint32_t>& worn);
    void settle(const TreePm& s);
    template <class T> T* room(GravityGpu::Buffer b, size_t n) { return static_cast<T*>(gpu_->room(b, (n ? n : 1) * sizeof(T))); }

    std::unique_ptr<GravityGpu> gpu_;
    GravParams constants_;
    double box_;
    int leaf_;
    std::vector<uint32_t> order_, order2_;             // the tree's particles in the solver's arrays
    std::vector<uint8_t> join_, join2_;                // how often the box is halved to the cell a particle shares with the one before
    GravParticle* place_ = nullptr;                    // the GPU's: their places, in that order
    std::vector<treepm::Item> item_;
    std::vector<Block> block_;
    std::vector<uint32_t> level_;                      // where each level's nodes start, and their number
    std::vector<uint64_t> key_, key2_;                 // of the blocks that are built again, with their particles
    std::vector<uint32_t> idx_, idx2_, to_;
    double fresh_ = 0.;                                // forces a particle of all since blocks were last built
    double way_ = 0.;                                  // the drift since the last whole build
    bool moments_due_ = true;
    size_t targets_ = 0, groups_ = 0;                  // at work
};

}  // namespace lamina
