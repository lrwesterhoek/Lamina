// open_gravity_gpu for tests: the kernels of metal/treepm.metal themselves, run on the CPU through tests/metal_shim, with
// the calls a Metal host makes. In place of src/analysis/sim/treepm_gpu.cc, so that the CPU's side of the GPU path and the
// kernels' logic are checked on any machine. LAMINA_TEST_GPU_FAIL=n: the n-th wait fails, as a GPU that gives up.
#undef _FORTIFY_SOURCE   // its longjmp refuses to go to another stack, which is what the shim's threads do
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/analysis/sim/treepm_gpu.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wattributes"
#else
#pragma clang diagnostic ignored "-Wunknown-attributes"
#endif
#include "../metal/treepm.metal"
#undef kernel
#undef device
#undef constant
#undef threadgroup

namespace lamina {

namespace {

class Emulated : public GravityGpu {
    std::vector<uint32_t> mem_[kBuffers];
    int waits_ = 0;
    template <class T> T* at(Buffer b) { return reinterpret_cast<T*>(mem_[b].data()); }

public:
    std::string name() const override { return "the kernels on the CPU"; }
    void* room(Buffer b, size_t bytes) override {
        if (4 * mem_[b].size() < bytes) mem_[b].assign(bytes / 4 + bytes / 16 + 1, 0xdeadbeefu);
        return mem_[b].data();
    }
    void moments(const GravParams& p, const std::vector<uint32_t>& level) override {
        for (size_t l = level.size() - 1; l-- > 0;) {
            GravParams q = p;
            q.base = level[l];
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(level[l + 1] - level[l]); ++i)
                treeMoments(at<GravParticle>(kParticles), at<float>(kSoftening), at<GravNode>(kNodes), at<GravQuad>(kQuads), q, uint32_t(i));
        }
    }
    void forces(const GravParams& p, uint32_t groups) override {
        constexpr uint32_t kChunk = 1000;   // (a Metal host hands over some groups at a time too)
        for (uint32_t base = 0; base < groups; base += kChunk) {
            GravParams q = p;
            q.base = base;
#pragma omp parallel for schedule(dynamic, 8)
            for (int64_t g = 0; g < int64_t(std::min(kChunk, groups - base)); ++g)
                SimdGroup::here().run([&](uint32_t lane) {
                    treeForces(at<GravParticle>(kParticles), at<float>(kSoftening), at<GravNode>(kNodes), at<GravQuad>(kQuads), at<GravTarget>(kTargets),
                               at<uint32_t>(kGroups), at<GravForce>(kForces), q, at<GravCount>(kCounts), uint32_t(g), lane);
                });
        }
    }
    void wait() override {
        if (const char* f = std::getenv("LAMINA_TEST_GPU_FAIL"); f && ++waits_ == std::atoi(f)) throw std::runtime_error("a failure made up by the test");
    }
};

}  // namespace

std::unique_ptr<GravityGpu> open_gravity_gpu(std::string&, bool&) { return std::make_unique<Emulated>(); }
bool gravity_gpu_built() { return true; }

}  // namespace lamina
