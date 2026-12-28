// The mean-field passes' sums on the GPU (gpu_sums.h).
#include "gpu_sums.h"

#include "metal_pool.h"

#include <QGuiApplication>
#include <QtGui/qtguiglobal.h>
#ifndef LAMINA_NO_RHI
#include <rhi/qrhi.h>
#include <rhi/qshaderbaker.h>
#if QT_CONFIG(vulkan) && __has_include(<vulkan/vulkan.h>)
#define LAMINA_GPU_VULKAN 1
#include <QVulkanFunctions>
#include <QVulkanInstance>
#endif
#endif

#include "../posix_compat.h"

#if defined(Q_OS_WIN) && !defined(LAMINA_NO_RHI)
#define LAMINA_GPU_D3D11 1
#include <d3d11.h>
#include <dxgi.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <mutex>
#include <sstream>
#include <thread>

#include "../analysis/cancel.h"
#include "../analysis/explore_data.h"
#include "../analysis/explore_slice.h"
#include "../analysis/free_later.h"
#include "../analysis/util.h"

namespace lamina::app {

namespace ex = explore;

namespace {

std::string env_str(const char* k) {
    const char* e = std::getenv(k);
    return e ? e : "";
}
bool gpu_times() {                                         // LAMINA_GPU_TIMES=1: each pass's time on stderr
    static const bool on = [] {
        const char* e = std::getenv("LAMINA_GPU_TIMES");
        return e && *e && std::string(e) != "0";
    }();
    return on;
}
bool env_on(const char* k) {
    const std::string v = env_str(k);
    return !v.empty() && v != "0";
}
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::mutex& status_lock() {
    static std::mutex& m = *new std::mutex;
    return m;
}
std::string& status_text() {
    static std::string& s = *new std::string("the CPU makes the mean-field sums (the GPU is not set up yet)");
    return s;
}
void set_status(const std::string& s) {
    std::lock_guard<std::mutex> l(status_lock());
    status_text() = s;
}

}  // namespace

#ifdef LAMINA_NO_RHI

void start_gpu_sums() { set_status("the CPU makes the mean-field sums: this build's Qt (" QT_VERSION_STR ") has no RHI"); }
void stop_gpu_sums() {}

#else

namespace {

// The three passes, one shader each: planes normal to x (every x-layer of a slab added into a whole layer of sums
// kept across slabs), normal to y (a thread per cell of an x-layer's row, the line along y summed) and normal to z (a
// work group per line along z, its threads' sums added pairwise). Up to kMaxK planes a dispatch; each sum is a float
// with its compensation (Kahan), kept in hi and lo (the sum is hi + lo).
constexpr int kMaxK = 8;
constexpr const char* kCommon = R"(#version 450
// a: n, first layer s, end e, planes K; one.x = 1.0, a number the compiler cannot know: a fast-math compiler (Metal's
// default) may not fold the compensations' (t - s) - y to 0 through it
layout(std140, binding = 0) uniform P { ivec4 a; ivec4 idx[2]; vec4 one; } p;
layout(std430, binding = 1) readonly buffer V { float v[]; };            // x-layers s..e-1 (n x n x 3 each)
layout(std430, binding = 2) readonly buffer W { float w[]; };            // K x n: the planes' line kernels
layout(std430, binding = 3) buffer H { float hi[]; };                    // K x n x n x 3: the sums
layout(std430, binding = 4) buffer L { float lo[]; };                    // their compensations
layout(std430, binding = 5) buffer Q { float pl[]; };                    // K x n x n x 3: the planes' own velocity
int plane_index(int k) { return p.idx[k >> 2][k & 3]; }
)";

// The passes' code is written out here for each of the kMaxK planes, every sum and its compensation a scalar of its
// own and the compensated addition spelled inline: no arrays and no function taking a sum by reference. (Sums in
// arrays, added by an inout function, are addressed through pointers: SPIRV-Cross's Metal code then keeps them in
// thread memory, and each plane of a pass cost ~0.5 s more on an M1 Max whether the loops were unrolled or not.)
// A block 'if (K > k)' per plane: one shader per axis serves 1..kMaxK planes.
std::string repl(std::string t, const std::string& a, const std::string& b) {
    for (size_t at = 0; (at = t.find(a, at)) != std::string::npos; at += b.size()) t.replace(at, a.size(), b);
    return t;
}
// 'body' once per plane k (and component c where it says @c), @k / @c replaced by the numbers
std::string per_plane(const std::string& body, bool components = false) {
    std::string out;
    for (int k = 0; k < kMaxK; k++)
        for (int c = 0; c < (components ? 3 : 1); c++)
            out += repl(repl(body, "@k", std::to_string(k)), "@c", std::to_string(c));
    return out;
}
// the compensated addition of x to sum s with compensation c (Kahan), written inline
std::string kahan_inline(const std::string& s, const std::string& c, const std::string& x) {
    return "{ precise float y_ = (" + x + ") - " + c + "; precise float t_ = " + s + " + y_; " + c + " = ((t_ * p.one.x) - " +
           s + ") - y_; " + s + " = t_; }\n";
}

std::string pass_x() {
    std::string src = R"(
layout(local_size_x = 256) in;
void main() {
    const int n = p.a.x, s = p.a.y, e = p.a.z, K = p.a.w;
    const uint layer = uint(n) * uint(n) * 3u;
    const uint t = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 65535u * 256u;
    if (t >= layer) return;
)";
    src += per_plane("    float s@k = 0.0, c@k = 0.0;\n    const int i@k = plane_index(@k);\n");
    src += per_plane("    if (K > @k && s != 0) { s@k = hi[@ku * layer + t]; c@k = -lo[@ku * layer + t]; }\n");
    src += "    for (int i = s; i < e; i++) {\n        const float x = v[uint(i - s) * layer + t];\n";
    src += per_plane("        if (K > @k) { " + kahan_inline("s@k", "c@k", "w[@k * n + i] * x") +
                     "            if (i == i@k) pl[@ku * layer + t] = x; }\n");
    src += "    }\n";
    src += per_plane("    if (K > @k) { hi[@ku * layer + t] = s@k; lo[@ku * layer + t] = -c@k; }\n");
    return src + "}\n";
}

std::string pass_y() {
    std::string src = R"(
layout(local_size_x = 256) in;
void main() {
    const int n = p.a.x, s = p.a.y, K = p.a.w;
    const uint row = uint(n) * 3u, layer = uint(n) * row;
    const uint t = gl_GlobalInvocationID.x, i = gl_GlobalInvocationID.y;    // cell t of x-layer s + i's rows
    if (t >= row) return;
    const uint base = i * layer + t, dst = (uint(s) + i) * row + t;
)";
    src += per_plane("    float s@k = 0.0, c@k = 0.0;\n    const int i@k = plane_index(@k);\n");
    src += "    for (int j = 0; j < n; j++) {\n        const float x = v[base + uint(j) * row];\n";
    src += per_plane("        if (K > @k) { " + kahan_inline("s@k", "c@k", "w[@k * n + j] * x") +
                     "            if (j == i@k) pl[@ku * layer + dst] = x; }\n");
    src += "    }\n";
    src += per_plane("    if (K > @k) { hi[@ku * layer + dst] = s@k; lo[@ku * layer + dst] = -c@k; }\n");
    return src + "}\n";
}

std::string pass_z() {
    std::string src = R"(
layout(local_size_x = 64) in;
shared float sh[64 * 24], sl[64 * 24];
void main() {
    const int n = p.a.x, s = p.a.y, K = p.a.w;
    const uint row = uint(n) * 3u, layer = uint(n) * row;
    const uint j = gl_WorkGroupID.x, i = gl_WorkGroupID.y, tid = gl_LocalInvocationID.x;   // line (s + i, j)
    const uint base = i * layer + j * row, dst = ((uint(s) + i) * uint(n) + j) * 3u;
)";
    src += per_plane("    float s@k_@c = 0.0, c@k_@c = 0.0;\n", true);
    src += per_plane("    const int i@k = plane_index(@k);\n");
    src += "    for (uint l = tid; l < uint(n); l += 64u) {\n"
           "        const float x0 = v[base + l * 3u], x1 = v[base + l * 3u + 1u], x2 = v[base + l * 3u + 2u];\n";
    std::string per = "        if (K > @k) {\n            const float w@k = w[@k * n + int(l)];\n";
    for (int c = 0; c < 3; c++)
        per += "            " + kahan_inline("s@k_" + std::to_string(c), "c@k_" + std::to_string(c),
                                             "w@k * x" + std::to_string(c));
    per += "            if (int(l) == i@k) { pl[@ku * layer + dst] = x0; pl[@ku * layer + dst + 1u] = x1; "
           "pl[@ku * layer + dst + 2u] = x2; }\n        }\n";
    src += per_plane(per) + "    }\n";
    src += per_plane("    if (K > @k) { sh[tid * 24u + @ku * 3u + @cu] = s@k_@c; sl[tid * 24u + @ku * 3u + @cu] = -c@k_@c; }\n", true);
    src += R"(    barrier();
    const int Q = K * 3;
    for (uint h = 32u; h > 0u; h >>= 1) {
        if (tid < h) {
            for (int q = 0; q < Q; q++) {
                // (a_hi + a_lo) + (b_hi + b_lo), the rounding of the his kept (Knuth's two-sum)
                const uint a = tid * 24u + uint(q), b = (tid + h) * 24u + uint(q);
                precise float x = sh[a] + sh[b];
                precise float z = x * p.one.x - sh[a];
                precise float r = (sh[a] - (x * p.one.x - z)) + (sh[b] - z);
                sh[a] = x;
                sl[a] = sl[a] + sl[b] + r;
            }
        }
        barrier();
    }
    if (tid == 0u)
        for (int q = 0; q < Q; q++) {
            const int k = q / 3, cc = q - k * 3;
            hi[uint(k) * layer + dst + uint(cc)] = sh[q];
            lo[uint(k) * layer + dst + uint(cc)] = sl[q];
        }
}
)";
    return src;
}

QShader bake(const std::string& src, std::string& err) {
    QShaderBaker b;
    b.setGeneratedShaderVariants({QShader::StandardShader});
    b.setGeneratedShaders({{QShader::SpirvShader, 100}, {QShader::MslShader, 12}, {QShader::GlslShader, 430},
                           {QShader::HlslShader, 50}});
    b.setSourceString(QByteArray::fromStdString(src), QShader::ComputeStage);
    QShader s = b.bake();
    if (!s.isValid()) err = "a GPU shader did not compile: " + b.errorMessage().toStdString();
    return s;
}

constexpr int64_t kSlabMax = int64_t(128) << 20;         // a storage binding's size every Vulkan device allows
// a slab's bytes: kSlabMax, or less (LAMINA_GPU_SLAB_BYTES: tests, many slabs on a small grid)
int64_t slab_bytes() {
    static const int64_t b = [] {
        const std::string e = env_str("LAMINA_GPU_SLAB_BYTES");
        const int64_t v = e.empty() ? kSlabMax : int64_t(std::atof(e.c_str()));
        return std::max<int64_t>(1, std::min(kSlabMax, v));
    }();
    return b;
}

int64_t ram_bytes() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return pages > 0 && page > 0 ? int64_t(pages) * int64_t(page) : int64_t(8) << 30;
}

struct Slab {
    QRhiBuffer* buf = nullptr;
    int64_t s = 0, e = 0;                                  // x-layers held
};

class GpuSums : public ex::GradientSums {
public:
#ifdef LAMINA_GPU_VULKAN
    explicit GpuSums(QVulkanInstance* vk) : vk_(vk) { thread_ = std::thread([this] { loop(); }); }
#else
    GpuSums() { thread_ = std::thread([this] { loop(); }); }
#endif
    ~GpuSums() override { shutdown(); }

    // the application is going (stop_gpu_sums, before Qt goes): no more work; the work queued is dropped (a caller
    // waiting on it makes its pass on the CPU), the job running stops at its next slab (a pass then counts as not
    // made), and the GPU's thread lets its device go and ends. Nothing then runs on it while the program exits: a
    // grid copy queued at the end would make the device and bake its shaders while exit() tears down Qt's shader
    // compiler (SIGSEGV, seen on the Mac), and a pass of several planes kept the window from closing for seconds
    void shutdown() {
        {
            std::lock_guard<std::mutex> l(lock_);
            stop_ = true;
            for (std::deque<Job>* q : {&front_, &back_}) {
                for (Job& j : *q)
                    if (j.done) j.done->set_value(false);
                q->clear();
            }
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    bool sums(const std::string& key, const char* cube, int64_t n, const std::function<void(int64_t, int64_t, char*)>& read,
              const std::vector<int>& axis, const std::vector<int64_t>& index, const std::vector<std::vector<double>>& w,
              std::vector<std::vector<double>>& normal, std::vector<std::vector<double>>& plane,
              const std::function<bool()>& given_up) override {
        if (broken_.load()) return false;
        const int64_t layer = n * n * 3 * 4;
        if (n < 2 || layer > kSlabMax) return false;
        if (!take(key, n, axis.size())) {
            if (gpu_times())
                std::cerr << "gpu sums: " << axis.size() << " plane(s), n " << n << ", left to the CPU ("
                          << (ex::background_thread() ? "ahead" : "a map") << ")" << std::endl;
            return false;
        }
        std::promise<bool> done;
        auto fut = done.get_future();
        Job job{[&] {
                    try {
                        return run(key, cube, n, read, axis, index, w, normal, plane, given_up);
                    } catch (const std::exception& e) {
                        give_up(std::string("the GPU failed (") + e.what() + "): the CPU makes the sums");
                        return false;
                    }
                },
                &done};
        {
            std::lock_guard<std::mutex> l(lock_);
            if (stop_) return false;                       // (the application going: the CPU)
            (ex::background_thread() ? back_ : front_).push_back(std::move(job));
        }
        cv_.notify_all();
        ex::ForegroundRead::Pause pause;                   // (a load this thread's map waits on may go on meanwhile)
        while (fut.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready) {
            if (!given_up()) continue;                     // (a job that runs stops by itself; one still queued goes)
            std::lock_guard<std::mutex> l(lock_);
            for (std::deque<Job>* q : {&front_, &back_})
                if (std::erase_if(*q, [&](const Job& j) { return j.done == &done; })) return false;
        }
        return fut.get();
    }

    // whether the GPU makes this pass; only with the grid kept there (warm() sends it, a pass never waits for that).
    // A map's own pass (the screen waits on it): when the GPU is idle (it never queues behind other work) and either
    // its time for that many planes is not measured yet (a map's single plane is the cheapest way to measure it) or it
    // was faster than the CPU's. Work ahead (slices, ranges; several planes a pass): once the GPU has been measured,
    // when it is estimated faster for that many planes. Once a single plane is measured slower on the GPU than on the
    // CPU, the GPU's best case, its copy of the grid is let go and not sent again. On the Mac (M1 Max, 1024^3) a kept
    // plane took ~0.3-0.5 s against the CPU's ~1.1 s, but each further plane of a pass ~0.5 s more, while the CPU's
    // pass of several planes costs about one. LAMINA_GPU_SUMS=always / never overrides (tests, --gpu-check).
    bool take(const std::string& key, int64_t n, size_t planes) {
        const char* fe = std::getenv("LAMINA_GPU_SUMS");
        const std::string force = fe ? fe : "";
        if (force == "always") return true;
        if (force == "never") return false;
        const bool background = ex::background_thread();
        std::lock_guard<std::mutex> l(lock_);
        if (stop_ || n != held_n_ || key != held_) return false;
        const bool measured = n == times_n_ && !gpu_ms_.empty();
        if (measured && slower_than_cpu(1)) {    // (let go of the grid: on the GPU's thread, nobody waiting)
            slower_n_ = n;
            back_.push_back(Job{[this] {
                                    forget();
                                    return true;
                                },
                                nullptr});
            cv_.notify_all();
            return false;
        }
        if (!background) {
            const bool idle = !running_ && front_.empty() && back_.empty();
            return idle && (!measured || !gpu_ms_.count(planes) || !slower_than_cpu(planes));
        }
        return measured && !slower_than_cpu(planes);
    }
    // the GPU's time for a pass of this many planes estimated from the nearest measured (time grows with the
    // planes), the CPU's (about the same whatever the planes); the GPU slower or as slow (false: faster, or the
    // CPU's not measured)
    bool slower_than_cpu(size_t planes) const {
        auto nearest = [&](const std::map<size_t, double>& m) {
            auto best = m.begin();
            for (auto it = m.begin(); it != m.end(); ++it)
                if (std::llabs(int64_t(it->first) - int64_t(planes)) < std::llabs(int64_t(best->first) - int64_t(planes)))
                    best = it;
            return best;
        };
        if (gpu_ms_.empty() || cpu_ms_.empty()) return false;
        const auto g = nearest(gpu_ms_), c = nearest(cpu_ms_);
        const double gpu = g->second * double(planes) / double(std::max<size_t>(1, g->first));
        return gpu >= c->second;
    }

    void warm(const std::string& key, int64_t n, std::shared_ptr<const void> owner, const char* data) override {
        if (broken_.load() || !data) return;
        if (const char* f = std::getenv("LAMINA_GPU_SUMS"); f && std::string(f) == "never") return;
        std::lock_guard<std::mutex> l(lock_);
        if (stop_ || warming_ || (key == held_ && n == held_n_)) return;
        if (n == slower_n_) return;                         // (measured slower on this grid size: not sent again)
        warming_ = true;
        back_.push_back(Job{[this, key, n, owner, data] {
                                try {
                                    send_grid(key, n, data);
                                } catch (const std::exception& e) {
                                    give_up(std::string("the GPU failed (") + e.what() + "): the CPU makes the sums");
                                }
                                std::lock_guard<std::mutex> l(lock_);
                                warming_ = false;
                                return true;
                            },
                            nullptr});
        cv_.notify_all();
    }

    // the grid sent whole and kept (when it fits the GPU's share), slab by slab; on the GPU's thread
    void send_grid(const std::string& key, int64_t n, const char* data) {
        if (!device()) return;
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t layer = n * n * 3 * 4, per_slab = std::max<int64_t>(1, slab_bytes() / layer);
        if (n * layer > keep_bytes_ || layer > kSlabMax) return;
        if (kept_key_ == key && kept_n_ == n && kept_complete_) return;
        forget();
        kept_key_ = key, kept_n_ = n;
        for (int64_t s = 0; s < n; s += per_slab) {
            if (stopping()) return;                         // (the application going: the copy left unfinished)
            const int64_t e = std::min(n, s + per_slab), bytes = (e - s) * layer;
            kept_.push_back(Slab{storage(bytes), s, e});
            QRhiResourceUpdateBatch* u = rhi_->nextResourceUpdateBatch();
            u->uploadStaticBuffer(kept_.back().buf, 0, quint32(bytes), data + s * layer);
            QRhiCommandBuffer* cb = nullptr;
            if (rhi_->beginOffscreenFrame(&cb) != QRhi::FrameOpSuccess) throw std::runtime_error("no GPU frame");
            cb->resourceUpdate(u);
            if (rhi_->endOffscreenFrame() != QRhi::FrameOpSuccess) throw std::runtime_error("the GPU frame failed");
        }
        kept_complete_ = true;
        {
            std::lock_guard<std::mutex> l(lock_);
            held_ = key, held_n_ = n;
        }
        if (gpu_times())
            std::cerr << "gpu sums: grid sent and kept, n " << n << ", " << double(n * layer) / gb::kMemory << " GB, "
                      << ms_since(t0) << " ms" << std::endl;
    }
    // (not waited for: the caller may be the screen's thread, and a pass under way takes up to some seconds; a run, which
    // plans by the free memory, does wait: when_freed)
    void drop() override {
        const auto done = std::make_shared<std::promise<void>>();
        {
            std::lock_guard<std::mutex> l(lock_);
            if (stop_) return;
            held_.clear(), held_n_ = 0;
            front_.push_back(Job{[this, done] {
                                     forget();
                                     done->set_value();
                                     return true;
                                 },
                                 nullptr});
        }
        cv_.notify_all();
        lamina::FreeLater::here().add([gone = done->get_future().share()] { gone.wait(); });
    }

    void cpu_pass(int64_t n, size_t planes, double ms) override {
        std::lock_guard<std::mutex> l(lock_);
        if (n != times_n_) times_n_ = n, gpu_ms_.clear(), cpu_ms_.clear();
        cpu_ms_[planes] = ms;
    }

    bool holds(const std::string& key, int64_t n) const override {
        std::lock_guard<std::mutex> l(lock_);
        return n == held_n_ && key == held_;
    }

private:
    struct Job {
        std::function<bool()> work;
        std::promise<bool>* done;
    };
    bool stopping() {
        std::lock_guard<std::mutex> l(lock_);
        return stop_;
    }

    void loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> l(lock_);
                cv_.wait(l, [&] { return stop_ || !front_.empty() || !back_.empty(); });
                if (stop_ && front_.empty() && back_.empty()) break;
                auto& q = !front_.empty() ? front_ : back_;
                job = std::move(q.front());
                q.pop_front();
                running_ = true;
            }
            const bool r = [&] {
                const MetalPool pool;
                return job.work();
            }();
            {
                std::lock_guard<std::mutex> l(lock_);
                running_ = false;
            }
            if (job.done) job.done->set_value(r);
        }
        release_all();
        delete rhi_;
        rhi_ = nullptr;
    }

    void give_up(const std::string& why) {
        broken_ = true;
        set_status(why);
        if (gpu_times()) std::cerr << "gpu sums: " << why << std::endl;
        release_all();
    }

    // ---- the device, made at the first pass on this thread
    bool device() {
        if (rhi_) return true;
        if (tried_) return false;
        tried_ = true;
        const std::string want = [] {
            std::string s = env_str("LAMINA_RHI");
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            return s;
        }();
#if defined(Q_OS_MACOS)
        if (want.empty() || want == "metal") {
            QRhiMetalInitParams p;
            rhi_ = QRhi::create(QRhi::Metal, &p);
            backend_ = "Metal";
        }
#endif
#ifdef LAMINA_GPU_D3D11
        // Windows: Direct3D 11 first (every Windows GPU driver has it); Vulkan when LAMINA_RHI=vulkan
        if (!rhi_ && (want.empty() || want == "d3d11")) {
            QRhiD3D11InitParams p;
            rhi_ = QRhi::create(QRhi::D3D11, &p);
            backend_ = "Direct3D 11";
        }
#endif
#ifdef LAMINA_GPU_VULKAN
        if (!rhi_ && vk_ && (want.empty() || want == "vulkan")) {
            QRhiVulkanInitParams p;
            p.inst = vk_;
            rhi_ = QRhi::create(QRhi::Vulkan, &p);
            backend_ = "Vulkan";
        }
#endif
        if (!rhi_) {
            give_up(want == "none" ? "the CPU makes the mean-field sums (LAMINA_RHI=none)"
                                   : "the CPU makes the mean-field sums: no GPU device through Qt's RHI here");
            return false;
        }
        if (!rhi_->isFeatureSupported(QRhi::Compute) || !rhi_->isFeatureSupported(QRhi::ReadBackNonUniformBuffer)) {
            give_up("the CPU makes the mean-field sums: the " + backend_ + " device has no compute shaders");
            return false;
        }
        device_ = rhi_->driverInfo().deviceName.toStdString();
        // the GPU's share for a kept grid: LAMINA_GPU_SUMS_GB, else a quarter of the RAM on a GPU that shares it
        // (Apple's, integrated ones), else 60% of the device's own memory
        keep_bytes_ = ram_bytes() / 4;
#ifdef LAMINA_GPU_VULKAN
        if (backend_ == "Vulkan") {
            auto* h = static_cast<const QRhiVulkanNativeHandles*>(rhi_->nativeHandles());
            QVulkanFunctions* f = vk_->functions();
            VkPhysicalDeviceProperties props{};
            f->vkGetPhysicalDeviceProperties(h->physDev, &props);
            if (props.limits.maxStorageBufferRange < uint32_t(kSlabMax)) {
                give_up("the CPU makes the mean-field sums: the Vulkan device's storage buffers are too small");
                return false;
            }
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                VkPhysicalDeviceMemoryProperties mp{};
                f->vkGetPhysicalDeviceMemoryProperties(h->physDev, &mp);
                VkDeviceSize best = 0;
                for (uint32_t i = 0; i < mp.memoryHeapCount; i++)
                    if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                        best = std::max(best, mp.memoryHeaps[i].size);
                keep_bytes_ = int64_t(double(best) * 0.6);
            }
        }
#endif
#ifdef LAMINA_GPU_D3D11
        if (backend_ == "Direct3D 11") {
            // the adapter's own memory (DXGI): a discrete GPU keeps 60% of it; an integrated one (shared memory, little
            // or none of its own) or Windows' software renderer makes the sums only when asked (LAMINA_GPU_SUMS=auto
            // or always), as on Apple silicon, where the GPU on shared memory measured slower than the CPU
            auto* h = static_cast<const QRhiD3D11NativeHandles*>(rhi_->nativeHandles());
            SIZE_T dedicated = 0;
            bool software = false;
            IDXGIDevice* dx = nullptr;
            if (h && h->dev &&
                SUCCEEDED(static_cast<ID3D11Device*>(h->dev)->QueryInterface(__uuidof(IDXGIDevice), (void**)&dx))) {
                IDXGIAdapter* ad = nullptr;
                if (SUCCEEDED(dx->GetAdapter(&ad))) {
                    DXGI_ADAPTER_DESC desc{};
                    if (SUCCEEDED(ad->GetDesc(&desc))) {
                        dedicated = desc.DedicatedVideoMemory;
                        software = desc.VendorId == 0x1414;   // Microsoft: the WARP software renderer
                    }
                    ad->Release();
                }
                dx->Release();
            }
            const std::string m = env_str("LAMINA_GPU_SUMS");
            if ((software || dedicated < (SIZE_T(1) << 30)) && m != "auto" && m != "always") {
                give_up(std::string("the CPU makes the mean-field sums (") +
                        (software ? "no GPU, only Windows' software renderer" : "integrated GPU on shared memory") +
                        "; LAMINA_GPU_SUMS=auto tries it)");
                return false;
            }
            if (dedicated >= (SIZE_T(1) << 30)) keep_bytes_ = int64_t(double(dedicated) * 0.6);
        }
#endif
        if (const char* g = std::getenv("LAMINA_GPU_SUMS_GB"); g && *g) keep_bytes_ = int64_t(std::atof(g) * gb::kMemory);
        std::string err;
        const QShader shaders[3] = {bake(std::string(kCommon) + pass_x(), err), bake(std::string(kCommon) + pass_y(), err),
                                    bake(std::string(kCommon) + pass_z(), err)};
        if (!err.empty()) {
            give_up("the CPU makes the mean-field sums: " + err);
            return false;
        }
        for (int a = 0; a < 3; a++) shader_[a] = shaders[a];
        set_status(backend_ + " (" + device_ + ") makes the mean-field sums");
        return true;
    }

    // ---- buffers
    QRhiBuffer* storage(int64_t bytes) {
        QRhiBuffer* b = rhi_->newBuffer(QRhiBuffer::Static, QRhiBuffer::StorageBuffer, quint32(bytes));
        if (!b->create()) {
            delete b;
            throw std::runtime_error("no GPU memory for " + std::to_string(bytes >> 20) + " MB");
        }
        return b;
    }
    void forget() {
        for (auto& [k, srb] : srbs_) delete srb;
        srbs_.clear();
        for (Slab& s : kept_) delete s.buf;
        kept_.clear();
        kept_key_.clear();
        kept_n_ = 0;
        kept_complete_ = false;
        std::lock_guard<std::mutex> l(lock_);
        held_.clear();
        held_n_ = 0;
    }
    void release_outputs() {
        for (auto& [k, srb] : srbs_) delete srb;
        srbs_.clear();
        for (int g = 0; g < 3; g++)
            for (QRhiBuffer*& b : out_[g]) {
                delete b;
                b = nullptr;
            }
        for (QRhiBuffer*& b : wbuf_) {
            delete b;
            b = nullptr;
        }
        for (QRhiBuffer*& b : stream_) {
            delete b;
            b = nullptr;
        }
        delete ubuf_;
        ubuf_ = nullptr;
        out_n_ = 0;
    }
    void release_all() {
        if (!rhi_) return;
        forget();
        release_outputs();
        for (QRhiComputePipeline*& p : pipe_) {
            delete p;
            p = nullptr;
        }
        delete layout_srb_;
        layout_srb_ = nullptr;
    }

    // the outputs (per axis group: sums, compensations, planes; K planes each), the kernels, the parameters
    void outputs(int64_t n, int64_t slabs) {
        const int64_t plane_bytes = n * n * 3 * 4;
        const int64_t k_room = std::max<int64_t>(1, std::min<int64_t>(kMaxK, kSlabMax / plane_bytes));
        if (out_n_ != n || slabs * 3 > uslots_) {
            release_outputs();
            for (int g = 0; g < 3; g++)
                for (QRhiBuffer*& b : out_[g]) b = storage(k_room * plane_bytes);
            for (QRhiBuffer*& b : wbuf_) b = storage(k_room * n * 4);
            uslots_ = std::max<int64_t>(slabs * 3, 64);
            ustride_ = rhi_->ubufAligned(64);
            ubuf_ = rhi_->newBuffer(QRhiBuffer::Dynamic, QRhiBuffer::UniformBuffer, quint32(uslots_ * ustride_));
            if (!ubuf_->create()) throw std::runtime_error("no GPU uniform buffer");
            out_n_ = n;
            k_room_ = k_room;
        }
        if (!layout_srb_) {
            layout_srb_ = rhi_->newShaderResourceBindings();
            QRhiBuffer* any = out_[0][0];
            layout_srb_->setBindings({QRhiShaderResourceBinding::uniformBuffer(0, QRhiShaderResourceBinding::ComputeStage, ubuf_, 0, 64),
                                      QRhiShaderResourceBinding::bufferLoad(1, QRhiShaderResourceBinding::ComputeStage, any),
                                      QRhiShaderResourceBinding::bufferLoad(2, QRhiShaderResourceBinding::ComputeStage, any),
                                      QRhiShaderResourceBinding::bufferLoadStore(3, QRhiShaderResourceBinding::ComputeStage, any),
                                      QRhiShaderResourceBinding::bufferLoadStore(4, QRhiShaderResourceBinding::ComputeStage, any),
                                      QRhiShaderResourceBinding::bufferLoadStore(5, QRhiShaderResourceBinding::ComputeStage, any)});
            if (!layout_srb_->create()) throw std::runtime_error("no GPU bindings");
            for (int a = 0; a < 3; a++) {
                pipe_[a] = rhi_->newComputePipeline();
                pipe_[a]->setShaderStage({QRhiShaderStage::Compute, shader_[a]});
                pipe_[a]->setShaderResourceBindings(layout_srb_);
                if (!pipe_[a]->create()) throw std::runtime_error("the GPU could not set up a compute shader");
            }
        }
    }
    // the bindings of group g's dispatch over 'slab' with uniform slot 'u' (kept while the buffers are)
    QRhiShaderResourceBindings* bindings(int g, QRhiBuffer* slab, int64_t u) {
        const auto key = std::make_tuple(g, static_cast<void*>(slab), u);
        if (auto it = srbs_.find(key); it != srbs_.end()) return it->second;
        auto* srb = rhi_->newShaderResourceBindings();
        const auto st = QRhiShaderResourceBinding::ComputeStage;
        srb->setBindings({QRhiShaderResourceBinding::uniformBuffer(0, st, ubuf_, quint32(u * ustride_), 64),
                          QRhiShaderResourceBinding::bufferLoad(1, st, slab),
                          QRhiShaderResourceBinding::bufferLoad(2, st, wbuf_[g]),
                          QRhiShaderResourceBinding::bufferLoadStore(3, st, out_[g][0]),
                          QRhiShaderResourceBinding::bufferLoadStore(4, st, out_[g][1]),
                          QRhiShaderResourceBinding::bufferLoadStore(5, st, out_[g][2])});
        if (!srb->create()) {
            delete srb;
            throw std::runtime_error("no GPU bindings");
        }
        srbs_[key] = srb;
        return srb;
    }

    // ---- one pass
    struct Group {
        int axis = 0;
        std::vector<size_t> planes;                         // places in the request
    };

    bool run(const std::string& key, const char* cube, int64_t n, const std::function<void(int64_t, int64_t, char*)>& read,
             const std::vector<int>& axis, const std::vector<int64_t>& index, const std::vector<std::vector<double>>& w,
             std::vector<std::vector<double>>& normal, std::vector<std::vector<double>>& plane,
             const std::function<bool()>& given_up) {
        if (given_up() || !device()) return false;
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t layer = n * n * 3 * 4, per_slab = std::max<int64_t>(1, slab_bytes() / layer);
        const int64_t slabs = (n + per_slab - 1) / per_slab, grid_bytes = n * layer;
        // the planes in groups of one axis, at most K a group; a group is a dispatch per slab
        std::vector<Group> groups;
        outputs(n, slabs);
        for (int a = 0; a < 3; a++) {
            Group g;
            g.axis = a;
            for (size_t q = 0; q < axis.size(); q++) {
                if (axis[q] != a) continue;
                g.planes.push_back(q);
                if (int64_t(g.planes.size()) == k_room_) {
                    groups.push_back(g);
                    g.planes.clear();
                }
            }
            if (!g.planes.empty()) groups.push_back(g);
        }
        normal.assign(axis.size(), {});
        plane.assign(axis.size(), {});
        const int64_t cells3 = n * n * 3;
        // the grid: kept on the GPU (this pass sends what is not there yet) or sent slab by slab
        const bool keep = grid_bytes <= keep_bytes_;
        if (kept_key_ != key || kept_n_ != n) {
            forget();
            if (keep) {
                kept_key_ = key, kept_n_ = n;
                for (int64_t s = 0; s < n; s += per_slab) kept_.push_back(Slab{nullptr, s, std::min(n, s + per_slab)});
            }
        }
        const bool sent = keep && kept_complete_;
        std::vector<char> host;
        // groups 3 at a time (one output set each): each round a pass over the slabs
        std::vector<std::vector<float>> got_hi(axis.size()), got_lo(axis.size()), got_pl(axis.size());
        for (size_t g0 = 0; g0 < groups.size(); g0 += 3) {
            const size_t g1 = std::min(groups.size(), g0 + 3);
            // the uniform slots: slab b, group slot r at b * 3 + r
            QRhiResourceUpdateBatch* u = rhi_->nextResourceUpdateBatch();
            for (size_t gi = g0; gi < g1; gi++) {
                const Group& g = groups[gi];
                std::vector<float> wk(size_t(int64_t(g.planes.size()) * n));
                for (size_t k = 0; k < g.planes.size(); k++)
                    for (int64_t j = 0; j < n; j++) wk[k * size_t(n) + size_t(j)] = float(w[g.planes[k]][size_t(j)]);
                u->uploadStaticBuffer(wbuf_[gi - g0], 0, quint32(wk.size() * 4), wk.data());
                for (int64_t b = 0; b < slabs; b++) {
                    int32_t prm[16] = {int32_t(n), int32_t(b * per_slab), int32_t(std::min(n, (b + 1) * per_slab)),
                                       int32_t(g.planes.size()), 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0};
                    for (size_t k = 0; k < g.planes.size(); k++) prm[4 + k] = int32_t(index[g.planes[k]]);
                    const float one = 1.0f;
                    std::memcpy(&prm[12], &one, 4);
                    u->updateDynamicBuffer(ubuf_, quint32((b * 3 + int64_t(gi - g0)) * ustride_), 64, prm);
                }
            }
            auto dispatch = [&](QRhiCommandBuffer* cb, QRhiBuffer* slab, int64_t b) {
                const int64_t s = b * per_slab, e = std::min(n, s + per_slab);
                for (size_t gi = g0; gi < g1; gi++) {
                    const int a = groups[gi].axis;
                    cb->setComputePipeline(pipe_[a]);
                    cb->setShaderResources(bindings(int(gi - g0), slab, b * 3 + int64_t(gi - g0)));
                    if (a == 0) {
                        const int64_t groups_x = (n * n * 3 + 255) / 256;
                        cb->dispatch(int(std::min<int64_t>(groups_x, 65535)), int((groups_x + 65534) / 65535), 1);
                    } else if (a == 1) {
                        cb->dispatch(int((n * 3 + 255) / 256), int(e - s), 1);
                    } else {
                        cb->dispatch(int(n), int(e - s), 1);
                    }
                }
            };
            auto frame = [&](const std::function<void(QRhiCommandBuffer*)>& body) {
                QRhiCommandBuffer* cb = nullptr;
                if (rhi_->beginOffscreenFrame(&cb) != QRhi::FrameOpSuccess) throw std::runtime_error("no GPU frame");
                body(cb);
                if (rhi_->endOffscreenFrame() != QRhi::FrameOpSuccess) throw std::runtime_error("the GPU frame failed");
            };
            if (keep && kept_complete_) {
                // a few slabs a frame, so that the application going, or a map nobody waits for any more, stops a long
                // pass within a frame
                constexpr int64_t kFrameSlabs = 4;
                for (int64_t b0 = 0; b0 < slabs; b0 += kFrameSlabs) {
                    if (stopping() || given_up()) {
                        if (b0 == 0) u->release();
                        return false;
                    }
                    frame([&](QRhiCommandBuffer* cb) {
                        cb->beginComputePass(b0 == 0 ? u : nullptr);
                        for (int64_t b = b0; b < std::min(slabs, b0 + kFrameSlabs); b++) dispatch(cb, kept_[size_t(b)].buf, b);
                        cb->endComputePass();
                    });
                }
            } else {
                // slab by slab: read (or taken from the cached cube), sent, summed; kept when the grid fits
                for (int64_t b = 0; b < slabs; b++) {
                    if (stopping() || given_up()) {
                        if (b == 0) u->release();
                        return false;
                    }
                    const int64_t s = b * per_slab, e = std::min(n, s + per_slab), bytes = (e - s) * layer;
                    QRhiBuffer* buf = nullptr;
                    if (keep) {
                        if (!kept_[size_t(b)].buf) kept_[size_t(b)].buf = storage(bytes);
                        buf = kept_[size_t(b)].buf;
                    } else {
                        QRhiBuffer*& sb = stream_[size_t(b % 2)];
                        if (!sb) sb = storage(per_slab * layer);
                        buf = sb;
                    }
                    QRhiResourceUpdateBatch* up = b == 0 ? u : rhi_->nextResourceUpdateBatch();
                    if (cube) {
                        up->uploadStaticBuffer(buf, 0, quint32(bytes), cube + s * layer);
                    } else {
                        host.resize(size_t(bytes));
                        try {
                            read(s, e, host.data());
                        } catch (const lamina::Cancelled&) {
                            up->release();
                            return false;
                        }
                        up->uploadStaticBuffer(buf, 0, quint32(bytes), host.data());
                    }
                    frame([&](QRhiCommandBuffer* cb) {
                        cb->beginComputePass(up);
                        dispatch(cb, buf, b);
                        cb->endComputePass();
                    });
                }
                if (keep) {
                    kept_complete_ = true;
                    std::lock_guard<std::mutex> l(lock_);
                    held_ = key, held_n_ = n;
                }
            }
            // read the outputs back
            std::vector<QRhiReadbackResult> rb(size_t(g1 - g0) * 3);
            frame([&](QRhiCommandBuffer* cb) {
                QRhiResourceUpdateBatch* r = rhi_->nextResourceUpdateBatch();
                for (size_t gi = g0; gi < g1; gi++) {
                    const quint32 bytes = quint32(int64_t(groups[gi].planes.size()) * cells3 * 4);
                    for (int o = 0; o < 3; o++) r->readBackBuffer(out_[gi - g0][o], 0, bytes, &rb[(gi - g0) * 3 + size_t(o)]);
                }
                cb->resourceUpdate(r);
            });
            for (size_t gi = g0; gi < g1; gi++) {
                const Group& g = groups[gi];
                for (size_t k = 0; k < g.planes.size(); k++) {
                    const size_t q = g.planes[k];
                    const float* h = reinterpret_cast<const float*>(rb[(gi - g0) * 3].data.constData()) + k * size_t(cells3);
                    const float* lo = reinterpret_cast<const float*>(rb[(gi - g0) * 3 + 1].data.constData()) + k * size_t(cells3);
                    const float* pv = reinterpret_cast<const float*>(rb[(gi - g0) * 3 + 2].data.constData()) + k * size_t(cells3);
                    if (rb[(gi - g0) * 3].data.size() < qsizetype(int64_t(g.planes.size()) * cells3 * 4))
                        throw std::runtime_error("a GPU read-back came short");
                    normal[q].resize(size_t(cells3));
                    plane[q].resize(size_t(cells3));
                    for (int64_t t = 0; t < cells3; t++) {
                        normal[q][size_t(t)] = double(h[t]) + double(lo[t]);
                        plane[q][size_t(t)] = double(pv[t]);
                    }
                }
            }
        }
        const double ms = ms_since(t0);
        if (sent) {
            std::lock_guard<std::mutex> l(lock_);
            if (n != times_n_) times_n_ = n, gpu_ms_.clear(), cpu_ms_.clear();
            gpu_ms_[axis.size()] = ms;
        }
        if (gpu_times())
            std::cerr << "gpu sums: " << axis.size() << " plane(s), n " << n << ", " << (sent ? "kept" : keep ? "sent, kept" : "sent")
                      << ", " << ms << " ms" << std::endl;
        if (keep) {
            std::ostringstream st;
            st.precision(3);
            st << backend_ << " (" << device_ << ") makes the mean-field sums; velocity kept on the GPU: "
               << double(grid_bytes) / gb::kMemory << " GB of " << double(keep_bytes_) / gb::kMemory << " GB";
            set_status(st.str());
        }
        return true;
    }

#ifdef LAMINA_GPU_VULKAN
    QVulkanInstance* vk_ = nullptr;
#endif
    std::thread thread_;
    mutable std::mutex lock_;
    std::condition_variable cv_;
    std::deque<Job> front_, back_;
    bool stop_ = false, running_ = false, warming_ = false;
    // the passes' times on this grid size (under lock_): the GPU's with the grid kept there, the CPU's with it in
    // memory, by the planes a pass makes (take)
    int64_t times_n_ = 0;
    std::map<size_t, double> gpu_ms_, cpu_ms_;
    int64_t slower_n_ = 0;                // the grid size the GPU was measured slower on (its grids not sent again)
    std::atomic<bool> broken_{false};

    QRhi* rhi_ = nullptr;
    bool tried_ = false;
    std::string backend_, device_;
    int64_t keep_bytes_ = 0;
    QShader shader_[3];
    QRhiShaderResourceBindings* layout_srb_ = nullptr;
    QRhiComputePipeline* pipe_[3] = {nullptr, nullptr, nullptr};
    QRhiBuffer* out_[3][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    QRhiBuffer* wbuf_[3] = {nullptr, nullptr, nullptr};
    QRhiBuffer* stream_[2] = {nullptr, nullptr};
    QRhiBuffer* ubuf_ = nullptr;
    int64_t uslots_ = 0, ustride_ = 0, out_n_ = 0, k_room_ = 1;
    std::map<std::tuple<int, void*, int64_t>, QRhiShaderResourceBindings*> srbs_;
    std::vector<Slab> kept_;
    std::string kept_key_;
    int64_t kept_n_ = 0;
    bool kept_complete_ = false;
    std::string held_;                    // kept_key_ once complete, for holds() on other threads (under lock_)
    int64_t held_n_ = 0;
};

#ifdef LAMINA_GPU_VULKAN
QVulkanInstance* g_vk = nullptr;                          // (made on the GUI thread; kept to the end)
#endif

}  // namespace

void start_gpu_sums() {
    static bool started = false;
    if (started) return;
    started = true;
    if (env_on("LAMINA_NO_GPU_SUMS")) {
        set_status("the CPU makes the mean-field sums (LAMINA_NO_GPU_SUMS)");
        return;
    }
    if (env_str("LAMINA_RHI") == "none") {
        set_status("the CPU makes the mean-field sums (LAMINA_RHI=none)");
        return;
    }
#if defined(Q_OS_MACOS)
    // off unless asked for (LAMINA_GPU_SUMS=auto or always): on Apple silicon the GPU made no view faster (the Mac's
    // gui-speed-10 bench, M1 Max 1024^3: Metal copied the 12.9 GB grid on its first use, so the first map it made took
    // 12-14 s against the CPU's 0.4 s, and the grid was then held twice in the shared memory)
    if (const std::string m = env_str("LAMINA_GPU_SUMS"); m != "auto" && m != "always") {
        set_status("the CPU makes the mean-field sums (Apple silicon: the GPU measured slower; LAMINA_GPU_SUMS=auto "
                   "tries it)");
        return;
    }
    ex::set_gradient_sums(std::make_shared<GpuSums>());
#elif defined(LAMINA_GPU_VULKAN) && !defined(LAMINA_GPU_D3D11)
    // the offscreen and minimal platforms have no Vulkan: QVulkanInstance::create() would abort the app there
    const QString platform = QGuiApplication::platformName();
    if (platform == "offscreen" || platform == "minimal") {
        set_status("the CPU makes the mean-field sums: Qt's " + platform.toStdString() + " platform has no Vulkan");
        return;
    }
    auto* vk = new QVulkanInstance;
    vk->setExtensions(QRhiVulkanInitParams::preferredInstanceExtensions());
    if (!vk->create()) {
        delete vk;
        set_status("the CPU makes the mean-field sums: no Vulkan here");
        return;
    }
    g_vk = vk;
    ex::set_gradient_sums(std::make_shared<GpuSums>(vk));
#elif defined(LAMINA_GPU_D3D11)
    // Windows: the device is made on first use (Direct3D 11; LAMINA_RHI=vulkan picks Vulkan)
#ifdef LAMINA_GPU_VULKAN
    QVulkanInstance* vk = nullptr;
    if (env_str("LAMINA_RHI") == "vulkan") {
        vk = new QVulkanInstance;
        vk->setExtensions(QRhiVulkanInitParams::preferredInstanceExtensions());
        if (!vk->create()) {
            delete vk;
            vk = nullptr;
        }
        g_vk = vk;
    }
    ex::set_gradient_sums(std::make_shared<GpuSums>(vk));
#else
    ex::set_gradient_sums(std::make_shared<GpuSums>());
#endif
#else
    set_status("the CPU makes the mean-field sums: this build's Qt has no Metal, Direct3D or Vulkan");
#endif
}

void stop_gpu_sums() {
    const auto g = std::dynamic_pointer_cast<GpuSums>(ex::gradient_sums_set());
    ex::set_gradient_sums(nullptr);
    if (g) g->shutdown();
}

#endif  // LAMINA_NO_RHI

std::string gpu_sums_status() {
    std::lock_guard<std::mutex> l(status_lock());
    return status_text();
}

int gpu_sums_check(const std::string& path) {
    namespace json = boost::json;
    std::ifstream f(path);
    if (!f) {
        std::cerr << path << ": cannot be read" << std::endl;
        return 2;
    }
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const json::object spec = parse_json(text).as_object();
    auto o = ex::opened_output(std::string(spec.at("output").as_string()));
    setenv("LAMINA_GPU_SUMS", "always", 0);             // (each pass on the GPU, whatever the times)
    if (const json::value* k = spec.if_contains("kept_gb"))
        setenv("LAMINA_GPU_SUMS_GB", std::to_string(k->to_number<double>()).c_str(), 1);
    start_gpu_sums();
    const std::shared_ptr<ex::GradientSums> gpu = ex::gradient_sums_set();
    json::array rows;
    for (const auto& pv : spec.at("planes").as_array()) {
        const int axis = int(pv.as_array().at(0).to_number<double>());
        const int64_t index = int64_t(pv.as_array().at(1).to_number<double>());
        json::object r{{"axis", axis}, {"index", index}};
        // the CPU's plane (no sums maker; the stores emptied without telling the GPU), the GPU's (the grid sent, then kept)
        ex::set_gradient_sums(nullptr);
        ex::drop_cubes();
        auto t0 = std::chrono::steady_clock::now();
        const auto cpu = ex::mean_field_gradient_plane(*o, axis, index);
        r["cpu_ms"] = ms_since(t0);
        if (gpu) {
            std::vector<std::vector<double>> got;
            for (int round = 0; round < 2; round++) {
                ex::set_gradient_sums(nullptr);
                ex::drop_cubes();
                ex::set_gradient_sums(gpu);
                t0 = std::chrono::steady_clock::now();
                got.push_back(ex::mean_field_gradient_plane(*o, axis, index));
                r[round == 0 ? "gpu_ms" : "again_ms"] = ms_since(t0);
            }
            double big = 0, diff = 0;
            for (size_t i = 0; i < cpu.size(); i++) {
                big = std::max(big, std::abs(cpu[i]));
                for (const auto& g : got) diff = std::max(diff, std::abs(cpu[i] - g[i]));
            }
            r["max_rel"] = big > 0 ? diff / big : diff;
        }
        rows.push_back(std::move(r));
    }
    // planes along one axis found together (one pass, several dispatch groups), each against the CPU's
    if (const json::value* pf = spec.if_contains("together")) {
        const int axis = int(pf->as_object().at("axis").to_number<double>());
        std::vector<int64_t> idx;
        for (const auto& v : pf->as_object().at("indices").as_array()) idx.push_back(int64_t(v.to_number<double>()));
        std::vector<std::vector<double>> cpu;
        ex::set_gradient_sums(nullptr);
        ex::drop_cubes();
        for (int64_t i : idx) cpu.push_back(ex::mean_field_gradient_plane(*o, axis, i));
        double rel = 0;
        if (gpu) {
            ex::drop_cubes();
            ex::set_gradient_sums(gpu);
            const auto sent = ex::mean_field_gradient_planes(*o, axis, idx);    // (one pass, the grid sent)
            ex::set_gradient_sums(nullptr);                 // (the planes forgotten, the grid left on the GPU)
            ex::drop_cubes();
            ex::set_gradient_sums(gpu);
            const auto t0 = std::chrono::steady_clock::now();
            const auto kept = ex::mean_field_gradient_planes(*o, axis, idx);    // (the grid kept)
            const double ms = ms_since(t0);
            for (size_t q = 0; q < idx.size(); q++)
                for (const auto* g : {&sent[q], &kept[q]}) {
                    double big = 0, diff = 0;
                    for (size_t i = 0; i < g->size(); i++)
                        big = std::max(big, std::abs(cpu[q][i])), diff = std::max(diff, std::abs(cpu[q][i] - (*g)[i]));
                    rel = std::max(rel, big > 0 ? diff / big : diff);
                }
            rows.push_back(json::object{{"axis", axis}, {"together", idx.size()}, {"gpu_ms", ms}, {"max_rel", rel}});
        }
    }
    json::object out{{"backend", gpu_sums_status()}, {"gpu", bool(gpu)}, {"planes", std::move(rows)}};
    std::cout << py_json_dumps(out) << std::endl;
    ex::set_gradient_sums(gpu);
    stop_gpu_sums();                                    // (the GPU's thread ended while Qt is still there)
    return 0;
}

}  // namespace lamina::app
