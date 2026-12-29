// The GPU of the tree solver (treepm.h): the tree's moments and the short-range forces, by the kernels of
// metal/treepm.metal. Metal on Apple silicon; elsewhere open_gravity_gpu gives none and the CPU does it all.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "treepm_gpu_params.h"

namespace lamina {

class GravityGpu {
public:
    enum Buffer { kParticles, kSoftening, kNodes, kQuads, kTargets, kGroups, kForces, kCounts, kBuffers };
    virtual ~GravityGpu() = default;
    virtual std::string name() const = 0;
    // memory that the CPU and the GPU both see, 'bytes' of it at least; what it held is lost when it has to grow. Throws.
    virtual void* room(Buffer b, size_t bytes) = 0;
    // Handed over and started, one after the other: the moments of all nodes (level: where each level's nodes start, and
    // their number at the end), the forces of 'groups' groups.
    virtual void moments(const GravParams& p, const std::vector<uint32_t>& level) = 0;
    virtual void forces(const GravParams& p, uint32_t groups) = 0;
    // until all of it is done; what failed is tried again, and throws when that does not help
    virtual void wait() = 0;
    double busy = 0.;   // seconds the GPU worked on it
};

// null, and why: this machine or this build has none, or (broken) it has one that does not work
std::unique_ptr<GravityGpu> open_gravity_gpu(std::string& why, bool& broken);
bool gravity_gpu_built();   // whether this build has any

}  // namespace lamina
