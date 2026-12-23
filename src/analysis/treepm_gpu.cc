// The tree solver's GPU (treepm_gpu.h): Metal on Apple silicon (LAMINA_METAL, the Makefile). The kernels' source is
// embedded at build time and compiled at the first use. Command buffers are handed over as the work comes and waited for
// together; every one can be run again from the same inputs, so a failed one is, with those after it.
#include "treepm_gpu.h"

#ifndef LAMINA_METAL

namespace lamina {
std::unique_ptr<GravityGpu> open_gravity_gpu(std::string& why, bool& broken) {
    why = "this build has no GPU code (it needs Apple silicon)", broken = false;
    return nullptr;
}
bool gravity_gpu_built() { return false; }
}  // namespace lamina

#else

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>

#include "../env_knobs.h"
#include "treepm_msl.h"

namespace lamina {

namespace {

constexpr uint32_t kGroupsAtOnce = 8192;    // groups a command buffer: some ten milliseconds, so that the screen gets its turns
constexpr int kTries = 4;                   // of one command buffer
constexpr NS::UInteger kQueued = 1024;      // that wait at most: the CPU goes on with the mesh once all are handed over

struct Pool {   // what Metal hands out unasked goes with it
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    ~Pool() { pool->release(); }
};

std::string text_of(const NS::Error* e) { return e && e->localizedDescription() ? e->localizedDescription()->utf8String() : "no reason given"; }

class MetalGravity : public GravityGpu {
    struct Work {
        GravParams p;
        uint32_t count = 0;               // groups; 0: the moments
        std::vector<uint32_t> level;
        MTL::CommandBuffer* buffer = nullptr;
    };
    MTL::Device* device_ = nullptr;
    MTL::CommandQueue* queue_ = nullptr;
    MTL::ComputePipelineState *moments_ = nullptr, *forces_ = nullptr;
    MTL::Buffer* mem_[kBuffers] = {};
    std::vector<Work> work_;
    // the test hook of the deposits' hosts (gpu_metal_retry.h): the k-th command buffer counts as failed, with
    // ':persist' every one from it on
    long fail_at_ = 0, seen_ = 0;
    bool fail_on_ = false;

    void start(Work& w) {
        const Pool pool;
        if (w.buffer) w.buffer->release();
        w.buffer = queue_->commandBuffer();
        if (!w.buffer) throw std::runtime_error("no command buffer");
        w.buffer->retain();
        MTL::ComputeCommandEncoder* e = w.buffer->computeCommandEncoder();
        e->setComputePipelineState(w.count ? forces_ : moments_);
        for (int b = 0; b < kBuffers; ++b)
            if (mem_[b]) e->setBuffer(mem_[b], 0, NS::UInteger(b < 7 ? b : 8));
        GravParams p = w.p;
        if (w.count) {
            e->setBytes(&p, sizeof p, 7);
            e->dispatchThreadgroups(MTL::Size(w.count, 1, 1), MTL::Size(kGravLanes, 1, 1));
        } else {   // (the dispatches of one encoder follow each other: a level finds the one below it done)
            const NS::UInteger wide = std::min<NS::UInteger>(moments_->maxTotalThreadsPerThreadgroup(), 256);
            for (size_t l = w.level.size() - 1; l-- > 0;) {
                p.base = w.level[l];
                e->setBytes(&p, sizeof p, 7);
                e->dispatchThreads(MTL::Size(w.level[l + 1] - w.level[l], 1, 1), MTL::Size(wide, 1, 1));
            }
        }
        e->endEncoding();
        w.buffer->commit();
    }
    bool failed(const Work& w, std::string& why) {
        w.buffer->waitUntilCompleted();
        ++seen_;
        if (w.buffer->status() == MTL::CommandBufferStatusError) {
            const Pool pool;
            why = text_of(w.buffer->error());
            return true;
        }
        busy += w.buffer->GPUEndTime() - w.buffer->GPUStartTime();
        if (fail_at_ > 0 && (seen_ == fail_at_ || (fail_on_ && seen_ > fail_at_))) {
            why = "injected fault (LAMINA_GPU_FAULT_AT)";
            return true;
        }
        return false;
    }

public:
    MetalGravity(std::string& why, bool& broken) {
        const Pool pool;
        broken = false;
        device_ = MTL::CreateSystemDefaultDevice();
        if (!device_) {
            why = "no Metal device";
            return;
        }
        if (!device_->supportsFamily(MTL::GPUFamilyApple7)) {   // sums over a SIMD-group
            why = "its GPU is older than Apple's M1";
            return;
        }
        broken = true;   // until all of it is there
        NS::Error* e = nullptr;
        MTL::Library* lib = device_->newLibrary(NS::String::string(TREEPM_MSL, NS::UTF8StringEncoding), nullptr, &e);
        if (!lib) {
            why = "its kernels do not compile: " + text_of(e);
            return;
        }
        for (auto [name, to] : {std::pair<const char*, MTL::ComputePipelineState**>{"treeMoments", &moments_}, {"treeForces", &forces_}}) {
            MTL::Function* f = lib->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
            *to = f ? device_->newComputePipelineState(f, &e) : nullptr;
            if (f) f->release();
            if (!*to) why = std::string("no pipeline for ") + name + ": " + text_of(e);
        }
        lib->release();
        if (moments_ && forces_ && (forces_->threadExecutionWidth() != kGravLanes || forces_->maxTotalThreadsPerThreadgroup() < kGravLanes))
            why = "its SIMD-groups have " + std::to_string(forces_->threadExecutionWidth()) + " threads, not " + std::to_string(kGravLanes);
        if (why.empty() && !(queue_ = device_->newCommandQueue(kQueued))) why = "no Metal command queue";
        broken = !why.empty();
        if (const char* f = Env::value("LAMINA_GPU_FAULT_AT")) fail_at_ = std::atol(f), fail_on_ = std::string(f).find(":persist") != std::string::npos;
    }
    ~MetalGravity() override {
        for (Work& w : work_) w.buffer->waitUntilCompleted(), w.buffer->release();
        for (MTL::Buffer* b : mem_)
            if (b) b->release();
        for (NS::Object* o : {static_cast<NS::Object*>(moments_), static_cast<NS::Object*>(forces_), static_cast<NS::Object*>(queue_), static_cast<NS::Object*>(device_)})
            if (o) o->release();
    }
    std::string name() const override {
        const Pool pool;
        return device_->name()->utf8String();
    }
    void* room(Buffer b, size_t bytes) override {
        if (!mem_[b] || mem_[b]->length() < bytes) {
            if (mem_[b]) mem_[b]->release();
            const size_t some = std::min<size_t>(bytes + bytes / 16 + 4096, std::max<size_t>(bytes, device_->maxBufferLength()));
            mem_[b] = device_->newBuffer(some, MTL::ResourceStorageModeShared);
            if (!mem_[b]) throw std::runtime_error("no " + std::to_string(bytes >> 20) + " MB for it");
        }
        return mem_[b]->contents();
    }
    void moments(const GravParams& p, const std::vector<uint32_t>& level) override {
        work_.push_back({p, 0, level, nullptr});
        start(work_.back());
    }
    void forces(const GravParams& p, uint32_t groups) override {
        for (uint32_t base = 0; base < groups; base += kGroupsAtOnce) {
            work_.push_back({p, std::min(kGroupsAtOnce, groups - base), {}, nullptr});
            work_.back().p.base = base;
            start(work_.back());
        }
    }
    void wait() override {
        std::string why;
        size_t from = 0;
        for (int t = 0;; ++t) {
            size_t bad = work_.size();
            for (size_t i = from; i < work_.size(); ++i)   // (the first one's reason: it takes those after it along)
                if (std::string w; failed(work_[i], w) && bad == work_.size()) bad = i, why = w;
            if (bad == work_.size()) break;
            if (bad > from) t = 0;   // another one than the last time
            std::fprintf(stderr, "  tree: a command buffer of the GPU failed (%s)%s\n", why.c_str(), t + 1 < kTries ? ": again" : "");
            if (t + 1 == kTries) {
                done();
                throw std::runtime_error(why);
            }
            sleep(unsigned(t));   // (the first time at once: it is often another program's fault)
            for (size_t i = from = bad; i < work_.size(); ++i) start(work_[i]);
        }
        done();
    }

private:
    void done() {
        for (Work& w : work_) w.buffer->release();
        work_.clear();
    }
};

}  // namespace

std::unique_ptr<GravityGpu> open_gravity_gpu(std::string& why, bool& broken) {
    why.clear();
    auto g = std::make_unique<MetalGravity>(why, broken);
    if (!why.empty()) return nullptr;
    return g;
}
bool gravity_gpu_built() { return true; }

}  // namespace lamina

#endif
