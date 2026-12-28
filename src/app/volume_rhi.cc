// The 3D view's GPU ray-march through Qt's RHI (volume_rhi.h).
#include "volume_rhi.h"

#include "metal_pool.h"
#include "scene_rhi.h"

#include <QByteArray>
#include <QGuiApplication>
#include <QtGui/qtguiglobal.h>
#ifndef LAMINA_NO_RHI
#include <QOffscreenSurface>
#include <QThread>
// (its header needs OpenGL's own, which a machine may lack)
#if QT_CONFIG(opengl) && (defined(Q_OS_MACOS) || __has_include(<GL/gl.h>))
#define LAMINA_RHI_GL_CONTEXT 1
#include <QOpenGLContext>
#endif
#include <rhi/qrhi.h>
#include <rhi/qshaderbaker.h>
// Vulkan only where its header is on the include path too (Homebrew's Qt has the feature, but QVulkanInstance and
// QRhiVulkanInitParams are declared only when <vulkan/vulkan.h> is found)
#if QT_CONFIG(vulkan) && __has_include(<vulkan/vulkan.h>)
#define LAMINA_RHI_VULKAN 1
#include <QVulkanInstance>
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace lamina::app {

namespace vol = explore::vol;

#ifdef LAMINA_NO_RHI
// built against a Qt without the RHI's headers or Shader Tools: no GPU (the 3D view's CPU ray-march draws the volume)
struct VolumeGpu::Impl {};
VolumeGpu::VolumeGpu() = default;
VolumeGpu::~VolumeGpu() = default;
VolumeGpu* VolumeGpu::get() { return nullptr; }
bool VolumeGpu::built() { return false; }
std::string VolumeGpu::why_not() { return "this build's Qt (" QT_VERSION_STR ") has no RHI headers or Shader Tools"; }
void VolumeGpu::give_up(const std::string&) {}
void VolumeGpu::prepare() {}
void VolumeGpu::let_go() {}
void VolumeGpu::shut() {}
std::string VolumeGpu::backend() const { return ""; }
std::string VolumeGpu::device() const { return ""; }
int64_t VolumeGpu::max_side() const { return 0; }
bool VolumeGpu::fits(const std::array<int64_t, 3>&) const { return false; }
void VolumeGpu::begin_upload(std::shared_ptr<const vol::Prepared>) {}
bool VolumeGpu::upload_step(double) { return false; }
bool VolumeGpu::ready(const std::string&, bool) const { return false; }
std::string VolumeGpu::key() const { return ""; }
void VolumeGpu::forget() {}
int64_t VolumeGpu::held_bytes() const { return 0; }
void VolumeGpu::set_table(const vol::MarchTable&) {}
void VolumeGpu::set_surfaces(const vol::Surfaces&) {}
QImage VolumeGpu::render(const view3d::Camera&, const view3d::V3&, const view3d::V3&, int, int, bool, bool, bool,
                         const std::atomic<bool>*) {
    return {};
}
void VolumeGpu::set_scene(std::shared_ptr<const explore::scene::Scene>) {}
QImage VolumeGpu::render_scene(const view3d::Camera&, const view3d::V3&, const view3d::V3&, int, int, bool, bool, bool,
                               const std::array<float, 3>&, bool, int, const std::atomic<bool>*) {
    return {};
}
bool VolumeGpu::warm_scene() { return false; }
void VolumeGpu::shrink_scene(int, int) {}
const vol::MarchParams& VolumeGpu::last_params() const {
    static const vol::MarchParams p{};
    return p;
}
double VolumeGpu::last_ms() const { return 0; }
const std::vector<uint8_t>* VolumeGpu::levels_of(bool) const { return nullptr; }
const std::vector<uint8_t>* VolumeGpu::blocks_of(bool) const { return nullptr; }
std::array<int64_t, 3> VolumeGpu::shape_of(bool) const { return {0, 0, 0}; }
#else

namespace {

const char* kVertex = R"(#version 440
void main() {                   // one triangle covering the picture
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
)";

// volume3d.cc's raymarch_cpu is this, step for step, on the CPU
const char* kFragment = R"(#version 440
layout(location = 0) out vec4 frag;
layout(std140, binding = 0) uniform March {
    vec4 q0;      // the target plane's point under picture point (x, y): q0 + x qx + y qy (cell units); w: perspective
    vec4 qx;      // w: the level from the 8 cells in float32 (levelExact), not the hardware filter
    vec4 qy;
    vec4 eye;     // perspective: the eye; orthographic: the rays' direction (cell units)
    vec4 shape;   // cells along axes 0, 1, 2; w: block side B
    vec4 cell;    // Mpc per cell; w: k = step / reference thickness
    vec4 nb;      // blocks along axes 0, 1, 2; w: the step (Mpc)
    vec4 view;    // the view's pixels per picture pixel; z: a ray ends once this opaque; w: masked
    vec4 opts;    // transparent levels c0..c1; z: shade; w: jitter
    vec4 sinfo;   // choice 49: x the surfaces' count; y: a region (choice 50); z: cells per region block; w: debug
    vec4 sreg;    // the region's blocks along axes 0, 1, 2
    vec4 slev[2]; // the surfaces' level positions
    vec4 scol[8]; // their straight colours and opacities
} u;
layout(binding = 1) uniform sampler3D vol;     // levels / 255 (r) and, masked, 1 where a cell has a value (g);
layout(binding = 2) uniform sampler2D lut;     // texel (s, t, r) = cell (k2, k1, k0); lut: 256 x 1 straight RGB and a
layout(binding = 3) uniform sampler3D occ;     // reference cell's opacity; occ: per block its max and smallest non-zero
layout(binding = 4) uniform sampler3D reg;     // the basin's blocks (1: inside)

// (not 'level': metal::level in MSL). textureLod, not texture: the march samples in control flow that differs from
// pixel to pixel (blocks skipped, crossings bisected), where implicit derivatives are undefined -- on Apple GPUs
// they made scattered samples wrong (a bisected crossing placed outside its basin, a shell's pixel lost)
// the trilinear level from the 8 cells in float32, as raymarch_cpu takes it (qx.w, with shells: the hardware filter's
// 8-bit weights put a few samples on the other side of a shell's value, a crossing lost or gained)
float levelExact(vec3 P, out float g) {
    vec3 f = P - 0.5;
    vec3 fl = floor(f);
    vec3 w = f - fl;
    ivec3 i0 = ivec3(fl), top = ivec3(u.shape.xyz) - 1;
    ivec3 a0 = clamp(i0, ivec3(0), top), a1 = clamp(i0 + 1, ivec3(0), top);
    float r = 0.0, gs = 0.0;
    for (int c = 0; c < 8; ++c) {
        bool b0 = ((c >> 2) & 1) == 1, b1 = ((c >> 1) & 1) == 1, b2 = (c & 1) == 1;
        float wt = (b0 ? w.x : 1.0 - w.x) * (b1 ? w.y : 1.0 - w.y) * (b2 ? w.z : 1.0 - w.z);
        ivec3 ix = ivec3(b0 ? a1.x : a0.x, b1 ? a1.y : a0.y, b2 ? a1.z : a0.z);
        float l = floor(texelFetch(vol, ix.zyx, 0).r * 255.0 + 0.5);
        r += wt * l;
        if (l > 0.0) gs += wt;
    }
    g = u.view.w > 0.5 ? gs : 1.0;
    return g > 0.002 ? clamp(r / g, 0.0, 255.0) : 0.0;
}

float levelAt(vec3 P, vec3 inv, out float g) {
    if (u.qx.w > 0.5) return levelExact(P, g);
    vec2 s = textureLod(vol, P.zyx * inv, 0.0).rg;
    g = u.view.w > 0.5 ? s.g : 1.0;
    return g > 0.002 ? clamp(255.0 * s.r / g, 0.0, 255.0) : 0.0;
}

uint hash2(uint x, uint y) {
    uint h = (x * 73856093u) ^ (y * 19349663u);
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return h;
}

void main() {
    vec2 xy = gl_FragCoord.xy * u.view.xy;     // row 0 of the read-back picture is its top row
    vec3 Q = u.q0.xyz + xy.x * u.qx.xyz + xy.y * u.qy.xyz;
    bool persp = u.q0.w > 0.5;
    vec3 O = persp ? u.eye.xyz : Q;
    vec3 D = persp ? Q - u.eye.xyz : u.eye.xyz;
    vec3 m = u.shape.xyz;
    float t0 = persp ? 0.0 : -3.0e38, t1 = 3.0e38;
    for (int b = 0; b < 3; ++b) {              // the ray's span inside the cube
        if (abs(D[b]) < 1e-30) {
            if (O[b] < 0.0 || O[b] > m[b]) { frag = vec4(0.0); return; }
        } else {
            float p = -O[b] / D[b], q = (m[b] - O[b]) / D[b];
            t0 = max(t0, min(p, q));
            t1 = min(t1, max(p, q));
        }
    }
    if (!(t0 < t1)) { frag = vec4(0.0); return; }
    vec3 Dp = D * u.cell.xyz;
    float len = length(Dp);
    if (!(len > 0.0)) { frag = vec4(0.0); return; }
    float dt = u.nb.w / len;                   // one sample per smallest cell length along the ray
    float jit = u.opts.w > 0.5 ? float(hash2(uint(gl_FragCoord.x), uint(gl_FragCoord.y)) >> 8) * (1.0 / 16777216.0) : 0.0;
    int n0 = int(ceil(t0 / dt - jit)), n1 = int(floor(t1 / dt - jit));
    n1 = min(n1, n0 + (1 << 20));
    vec3 inv = 1.0 / m.zyx;
    vec3 L = Dp / len;
    float B = u.shape.w, k = u.cell.w, c0 = u.opts.x, c1 = u.opts.y;
    ivec3 nbi = ivec3(u.nb.xyz);
    ivec3 cur = ivec3(-1);
    vec4 acc = vec4(0.0);
    int ns = int(u.sinfo.x);
    float rf = u.sinfo.y > 0.5 ? u.sinfo.z : 0.0;
    bool have = false;                         // the last valid sample (a surface crossing's start)
    float nDet = 0.0, nDrop = 0.0, nSmp = 0.0; // LAMINA_MARCH_DEBUG: crossings found, left out by the region, samples
    float lp = 0.0;
    vec3 Pp = vec3(0.0);
    for (int n = n0; n <= n1; ++n) {
        float t = (float(n) + jit) * dt;
        vec3 P = O + t * D;
        ivec3 b = clamp(ivec3(floor(P / B)), ivec3(0), nbi - 1);
        if (b != cur) {                        // a new block: only transparent levels in it? then past it
            cur = b;
            vec2 mm = texelFetch(occ, b.zyx, 0).rg * 255.0;
            bool straddle = false;             // a surface's value within the block's levels: not skipped
            for (int j = 0; j < ns; ++j) {
                float s0 = u.slev[j >> 2][j & 3];
                straddle = straddle || (s0 >= mm.y - 1.0 && s0 <= mm.x + 1.0);
            }
            if (mm.x < 0.5) have = false;      // no value in it: no crossing across it
            if (mm.x < 0.5 || (mm.y >= c0 - 0.5 && mm.x <= c1 + 0.5 && !straddle)) {
                float tx = 3.0e38;
                for (int a = 0; a < 3; ++a) {
                    if (abs(D[a]) <= 1e-30) continue;
                    float face = D[a] > 0.0 ? min(float(b[a] + 1) * B, m[a]) : float(b[a]) * B;
                    tx = min(tx, (face - O[a]) / D[a]);
                }
                n = max(n + 1, int(ceil(tx / dt - jit))) - 1;
                continue;
            }
        }
        float g;
        float lv = levelAt(P, inv, g);
        nSmp += 1.0;
        if (g <= 0.002) { have = false; continue; }
        if (ns > 0 && have) {                  // choice 49: the surfaces crossed since the last sample, in order
            float lastf = -1.0;
            for (int it = 0; it < ns; ++it) {
                float best = 2.0;
                int bj = -1;
                for (int j = 0; j < ns; ++j) {
                    float s0 = u.slev[j >> 2][j & 3];
                    if ((lp - s0) * (lv - s0) < 0.0) {
                        float f = (s0 - lp) / (lv - lp);
                        if (f > lastf && f < best) { best = f; bj = j; }
                    }
                }
                if (bj < 0) break;
                lastf = best;
                nDet += 1.0;
                float s0 = u.slev[bj >> 2][bj & 3];
                float fa = 0.0, fb = 1.0, va = lp - s0, vb = lv - s0;
                for (int r = 0; r < 6; ++r) {
                    float fm = 0.5 * (fa + fb);
                    float gm;
                    float vm = levelAt(Pp + fm * (P - Pp), inv, gm) - s0;
                    if (gm <= 0.002) break;
                    if (va * vm <= 0.0) { fb = fm; vb = vm; } else { fa = fm; va = vm; }
                }
                float fc = va != vb ? fa + (fb - fa) * (va / (va - vb)) : 0.5 * (fa + fb);
                vec3 Pc = Pp + fc * (P - Pp);
                if (rf > 0.0) {                // choice 50: only inside the void's basin
                    ivec3 rb = clamp(ivec3(floor(Pc / rf)), ivec3(0), ivec3(u.sreg.xyz) - 1);
                    if (texelFetch(reg, rb.zyx, 0).r < 0.5) { nDrop += 1.0; continue; }
                }
                float gg;
                vec3 gr = vec3(levelAt(Pc + vec3(1.0, 0.0, 0.0), inv, gg) - levelAt(Pc - vec3(1.0, 0.0, 0.0), inv, gg),
                               levelAt(Pc + vec3(0.0, 1.0, 0.0), inv, gg) - levelAt(Pc - vec3(0.0, 1.0, 0.0), inv, gg),
                               levelAt(Pc + vec3(0.0, 0.0, 1.0), inv, gg) - levelAt(Pc - vec3(0.0, 0.0, 1.0), inv, gg)) / u.cell.xyz;
                float steep = length(gr);
                float sh = steep > 1e-6 ? 0.35 + 0.65 * abs(dot(gr, L) / steep) : 1.0;
                vec4 S = u.scol[bj];
                float keep = 1.0 - acc.a;
                acc.rgb += keep * (S.rgb * (S.a * sh));
                acc.a += keep * S.a;
            }
            if (acc.a >= u.view.z) break;
        }
        have = true;
        lp = lv;
        Pp = P;
        int i0 = int(lv), i1 = min(i0 + 1, 255);
        vec4 e0 = texelFetch(lut, ivec2(i0, 0), 0), e1 = texelFetch(lut, ivec2(i1, 0), 0);
        vec4 e = e0 + (lv - float(i0)) * (e1 - e0);
        if (e.a <= 0.0) continue;
        float a = e.a >= 1.0 ? 1.0 : 1.0 - pow(1.0 - e.a, k);
        float sh = 1.0;
        if (u.opts.z > 0.5) {                  // choice 47: the level's gradient (per Mpc) against the ray
            float gg;
            vec3 gr = vec3(levelAt(P + vec3(1.0, 0.0, 0.0), inv, gg) - levelAt(P - vec3(1.0, 0.0, 0.0), inv, gg),
                           levelAt(P + vec3(0.0, 1.0, 0.0), inv, gg) - levelAt(P - vec3(0.0, 1.0, 0.0), inv, gg),
                           levelAt(P + vec3(0.0, 0.0, 1.0), inv, gg) - levelAt(P - vec3(0.0, 0.0, 1.0), inv, gg)) / u.cell.xyz;
            float steep = length(gr);
            if (steep > 1e-6) sh = 0.35 + 0.65 * abs(dot(gr, L) / steep);
        }
        float keep = 1.0 - acc.a;
        acc.rgb += keep * (e.rgb * (a * sh * g));
        acc.a += keep * (a * g);
        if (acc.a >= u.view.z) break;
    }
    frag = u.sinfo.w > 0.5 ? vec4(min(nDet, 255.0), min(nDrop, 255.0), mod(nSmp, 256.0), 255.0) / 255.0 : acc;
}
)";

QShader bake(const char* src, QShader::Stage stage, std::string& err) {
    QShaderBaker b;
    b.setGeneratedShaderVariants({QShader::StandardShader});
    b.setGeneratedShaders({{QShader::SpirvShader, 100}, {QShader::GlslShader, 330}, {QShader::MslShader, 12},
                           {QShader::HlslShader, 50}});
    b.setSourceString(src, stage);
    QShader s = b.bake();
    if (!s.isValid()) err = "the volume shader did not compile: " + b.errorMessage().toStdString();
    return s;
}

struct State {
    std::mutex lock;
#ifdef LAMINA_RHI_VULKAN
    std::unique_ptr<QVulkanInstance> vk;     // (these two made and freed on the GUI thread)
#endif
    std::unique_ptr<QOffscreenSurface> surface;
    bool prepared = false;
    std::unique_ptr<VolumeGpu> gpu;
    std::string why;
    bool tried = false;
};
State& state() {
    static State s;
    return s;
}

constexpr int64_t kSlabBytes = 24 << 20;
constexpr double kStripMs = 15.0;                // a strip of a picture that may be given up between two
constexpr int kStripRows = 16;                   // ... and its rows at least
constexpr int kLayers = 14, kQuickLayers = 6;    // a preset's surfaces drawn per pixel: settled, and while turning

struct Level {
    std::array<int64_t, 3> shape{0, 0, 0}, nb{0, 0, 0};
    std::shared_ptr<const std::vector<uint8_t>> q;
    std::vector<uint8_t> occ;
    bool masked = false;
    QRhiTexture* vol = nullptr;
    QRhiTexture* occt = nullptr;
    QRhiShaderResourceBindings* srb = nullptr;
    int64_t sent = 0;                        // layers (along axis 0) on the GPU
    bool occ_sent = false;
    bool complete() const { return vol && occt && sent == shape[0] && occ_sent; }
    int64_t bytes() const {
        return vol ? shape[0] * shape[1] * shape[2] * (masked ? 2 : 1) + nb[0] * nb[1] * nb[2] * 2 : 0;
    }
    void release() {
        delete srb;
        delete occt;
        delete vol;
        srb = nullptr, occt = nullptr, vol = nullptr;
        sent = 0, occ_sent = false;
    }
    void clear() {
        release();
        q.reset();
        occ.clear();
        shape = nb = {0, 0, 0};
        masked = false;
    }
};

}  // namespace

struct VolumeGpu::Impl {
    QRhi* rhi = nullptr;
    QShader vs, fs;
    std::string backend, device;
    int64_t max_side = 0;

    QRhiSampler* linear = nullptr;
    QRhiSampler* nearest = nullptr;
    QRhiBuffer* ubuf = nullptr;
    QRhiTexture* lut = nullptr;
    QRhiTexture* regt = nullptr;             // the surfaces' region (choice 50): its blocks, or 1 x 1 x 1 inside
    vol::Surfaces surfaces;
    bool reg_dirty = true;
    vol::MarchTable table;
    bool lut_dirty = true;
    QRhiTexture* target = nullptr;
    QRhiTextureRenderTarget *rt = nullptr, *rt_more = nullptr;             // from an empty picture; onto what is there
    QRhiRenderPassDescriptor *rp = nullptr, *rp_more = nullptr;
    QRhiGraphicsPipeline* pipeline = nullptr;
    QSize size;

    std::string key;
    std::shared_ptr<const vol::Prepared> prepared;
    Level full, half;
    // the blocks and the half are made on a thread
    std::thread worker;
    vol::Progress progress;
    std::mutex made_lock;
    bool made = false;
    std::vector<uint8_t> made_occ, made_half_occ;
    std::shared_ptr<const std::vector<uint8_t>> made_half;
    std::array<int64_t, 3> made_nb{0, 0, 0}, made_half_nb{0, 0, 0}, made_half_shape{0, 0, 0};
    bool made_half_masked = false;

    vol::MarchParams last;
    double last_ms = 0;
    std::shared_ptr<const explore::scene::Scene> scene;      // a preset's shapes, and what draws them
    SceneShaders shaders;
    std::unique_ptr<ScenePass> scenes;

    void stop_worker() {
        if (worker.joinable()) {
            progress.cancel = true;
            worker.join();
        }
        progress.cancel = false;
        std::lock_guard<std::mutex> l(made_lock);
        made = false;
        made_occ.clear(), made_half_occ.clear();
        made_half.reset();
    }

    void release_target() {
        delete pipeline;
        delete rt;
        delete rt_more;
        delete rp;
        delete rp_more;
        delete target;
        pipeline = nullptr, rt = rt_more = nullptr, rp = rp_more = nullptr, target = nullptr;
        size = QSize();
    }

    ~Impl() {
        stop_worker();
        scenes.reset();
        full.clear(), half.clear();
        release_target();
        delete lut;
        delete regt;
        delete ubuf;
        delete nearest;
        delete linear;
        delete rhi;
    }

    // one offscreen frame that sends 'u' (and draws nothing)
    void submit(QRhiResourceUpdateBatch* u) {
        const MetalPool pool;
        QRhiCommandBuffer* cb = nullptr;
        if (rhi->beginOffscreenFrame(&cb) != QRhi::FrameOpSuccess) {
            u->release();
            throw std::runtime_error("the GPU could not start a frame");
        }
        cb->resourceUpdate(u);
        if (rhi->endOffscreenFrame() != QRhi::FrameOpSuccess) throw std::runtime_error("the GPU could not finish a frame");
    }

    // give back at once what was dropped between frames: a backend keeps it for a frame or two, and none may follow
    void free_dropped() {
        const MetalPool pool;
        QRhiCommandBuffer* cb = nullptr;
        if (rhi->beginOffscreenFrame(&cb) == QRhi::FrameOpSuccess) rhi->endOffscreenFrame();
        rhi->finish();
    }

    // send layers of 'lv' until the slab budget: true when it has sent anything
    bool send_layers(Level& lv, QRhiResourceUpdateBatch* u, int64_t& bytes) {
        const int64_t layer = lv.shape[1] * lv.shape[2];
        QList<QRhiTextureUploadEntry> entries;
        while (lv.sent < lv.shape[0] && bytes < kSlabBytes) {
            const uint8_t* src = lv.q->data() + lv.sent * layer;
            QByteArray data;
            if (lv.masked) {
                data.resize(qsizetype(2 * layer));
                char* o = data.data();
                for (int64_t i = 0; i < layer; i++) o[2 * i] = char(src[i]), o[2 * i + 1] = src[i] ? char(255) : char(0);
            } else {
                data = QByteArray::fromRawData(reinterpret_cast<const char*>(src), qsizetype(layer));
            }
            QRhiTextureSubresourceUploadDescription sub(data);
            sub.setDataStride(quint32(lv.shape[2] * (lv.masked ? 2 : 1)));
            entries.append(QRhiTextureUploadEntry(int(lv.sent), 0, sub));
            bytes += layer * (lv.masked ? 2 : 1);
            lv.sent++;
        }
        if (entries.isEmpty()) return false;
        QRhiTextureUploadDescription desc;
        desc.setEntries(entries.cbegin(), entries.cend());
        u->uploadTexture(lv.vol, desc);
        return true;
    }

    void make_textures(Level& lv) {
        if (lv.vol) return;
        lv.vol = rhi->newTexture(lv.masked ? QRhiTexture::RG8 : QRhiTexture::R8, int(lv.shape[2]), int(lv.shape[1]),
                                 int(lv.shape[0]), 1, QRhiTexture::ThreeDimensional);
        if (!lv.vol->create()) {
            delete lv.vol;
            lv.vol = nullptr;
            throw std::runtime_error("the GPU has no room for a " + std::to_string(lv.shape[0]) + " x " +
                                     std::to_string(lv.shape[1]) + " x " + std::to_string(lv.shape[2]) + " volume");
        }
    }

    void send_blocks(Level& lv, QRhiResourceUpdateBatch* u) {
        lv.occt = rhi->newTexture(QRhiTexture::RG8, int(lv.nb[2]), int(lv.nb[1]), int(lv.nb[0]), 1,
                                  QRhiTexture::ThreeDimensional);
        if (!lv.occt->create()) throw std::runtime_error("the GPU could not hold the volume's blocks");
        const int64_t layer = lv.nb[1] * lv.nb[2] * 2;
        QList<QRhiTextureUploadEntry> entries;
        for (int64_t z = 0; z < lv.nb[0]; z++) {
            QRhiTextureSubresourceUploadDescription sub(
                QByteArray::fromRawData(reinterpret_cast<const char*>(lv.occ.data() + z * layer), qsizetype(layer)));
            sub.setDataStride(quint32(lv.nb[2] * 2));
            entries.append(QRhiTextureUploadEntry(int(z), 0, sub));
        }
        QRhiTextureUploadDescription desc;
        desc.setEntries(entries.cbegin(), entries.cend());
        u->uploadTexture(lv.occt, desc);
        lv.occ_sent = true;
    }

    void send_colours(QRhiResourceUpdateBatch* u) {
        if (!lut_dirty) return;
        QByteArray bytes(reinterpret_cast<const char*>(table.rgba.data()), qsizetype(table.rgba.size() * 16));
        u->uploadTexture(lut, QRhiTextureUploadDescription(QRhiTextureUploadEntry(0, 0, QRhiTextureSubresourceUploadDescription(bytes))));
        lut_dirty = false;
    }

    void make_srb(Level& lv) {
        if (lv.srb) return;
        lv.srb = rhi->newShaderResourceBindings();
        const auto F = QRhiShaderResourceBinding::FragmentStage;
        lv.srb->setBindings({QRhiShaderResourceBinding::uniformBuffer(0, F, ubuf),
                             QRhiShaderResourceBinding::sampledTexture(1, F, lv.vol, linear),
                             QRhiShaderResourceBinding::sampledTexture(2, F, lut, nearest),
                             QRhiShaderResourceBinding::sampledTexture(3, F, lv.occt, nearest),
                             QRhiShaderResourceBinding::sampledTexture(4, F, regt, nearest)});
        if (!lv.srb->create()) throw std::runtime_error("the GPU could not bind the volume");
    }

    void make_target(int w, int h, QRhiShaderResourceBindings* srb) {
        if (size == QSize(w, h) && pipeline) return;
        if (pipeline) {                      // another size: what draws into the picture stays
            target->setPixelSize(QSize(w, h));
            if (target->create() && rt->create() && rt_more->create()) {
                size = QSize(w, h);
                return;
            }
        }
        release_target();
        target = rhi->newTexture(QRhiTexture::RGBA8, QSize(w, h), 1,
                                 QRhiTexture::RenderTarget | QRhiTexture::UsedAsTransferSource);
        if (!target->create()) throw std::runtime_error("the GPU could not make a " + std::to_string(w) + " x " +
                                                        std::to_string(h) + " picture");
        rt = rhi->newTextureRenderTarget({target});
        rp = rt->newCompatibleRenderPassDescriptor();
        rt->setRenderPassDescriptor(rp);
        rt_more = rhi->newTextureRenderTarget({target}, QRhiTextureRenderTarget::PreserveColorContents);
        rp_more = rt_more->newCompatibleRenderPassDescriptor();
        rt_more->setRenderPassDescriptor(rp_more);
        if (!rt->create() || !rt_more->create()) throw std::runtime_error("the GPU could not draw into a picture");
        pipeline = rhi->newGraphicsPipeline();
        pipeline->setShaderStages({{QRhiShaderStage::Vertex, vs}, {QRhiShaderStage::Fragment, fs}});
        pipeline->setVertexInputLayout({});
        pipeline->setFlags(QRhiGraphicsPipeline::UsesScissor);
        pipeline->setShaderResourceBindings(srb);
        pipeline->setRenderPassDescriptor(rp);
        if (!pipeline->create()) throw std::runtime_error("the GPU could not set up the volume's shader");
        size = QSize(w, h);
    }
};

namespace {
std::string env_rhi() {
    const char* e = std::getenv("LAMINA_RHI");
    std::string s = e ? e : "";
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

// the backends tried, in turn
std::vector<std::string> backends() {
    if (const std::string want = env_rhi(); !want.empty()) return {want};
#if defined(Q_OS_MACOS)
    return {"metal"};
#elif defined(Q_OS_WIN)
    return {"d3d11", "vulkan", "opengl"};
#else
    return {"vulkan", "opengl"};
#endif
}

bool on_gui_thread() {
    const auto* app = QGuiApplication::instance();
    return app && QThread::currentThread() == app->thread();
}
}  // namespace

// a Vulkan instance and OpenGL's hidden surface: the platform's own, for a GPU then used on any one thread
void VolumeGpu::prepare() {
    State& s = state();
    std::lock_guard<std::mutex> l(s.lock);
    if (s.prepared || !on_gui_thread()) return;
    s.prepared = true;
    for (const auto& name : backends()) {
#ifdef LAMINA_RHI_VULKAN
        // the offscreen and minimal platforms have no Vulkan: QVulkanInstance::create() would abort the app there
        const QString platform = QGuiApplication::platformName();
        if (name == "vulkan" && platform != "offscreen" && platform != "minimal") {
            s.vk = std::make_unique<QVulkanInstance>();
            s.vk->setExtensions(QRhiVulkanInitParams::preferredInstanceExtensions());
            if (!s.vk->create()) s.vk.reset();
        }
#endif
#if QT_CONFIG(opengl)
        if (name == "opengl") s.surface.reset(QRhiGles2InitParams::newFallbackSurface());
#endif
    }
}

VolumeGpu::VolumeGpu() : d(std::make_unique<Impl>()) {
    [[maybe_unused]] State& s = state();     // (its lock is held: get())
    std::string tried;
    auto attempt = [&](const std::string& name) -> bool {
#if defined(Q_OS_MACOS)
        if (name == "metal") {
            QRhiMetalInitParams p;
            d->rhi = QRhi::create(QRhi::Metal, &p);
            d->backend = "Metal";
            return d->rhi != nullptr;
        }
#endif
#if defined(Q_OS_WIN)
        if (name == "d3d11") {
            QRhiD3D11InitParams p;
            d->rhi = QRhi::create(QRhi::D3D11, &p);
            d->backend = "Direct3D 11";
            return d->rhi != nullptr;
        }
#endif
#ifdef LAMINA_RHI_VULKAN
        if (name == "vulkan") {
            if (!s.vk) return false;
            QRhiVulkanInitParams p;
            p.inst = s.vk.get();
            d->rhi = QRhi::create(QRhi::Vulkan, &p);
            d->backend = "Vulkan";
            return d->rhi != nullptr;
        }
#endif
#if QT_CONFIG(opengl)
        if (name == "opengl") {
            if (!s.surface) return false;
#ifdef LAMINA_RHI_GL_CONTEXT
            if (!on_gui_thread() && !QOpenGLContext::supportsThreadedOpenGL()) return false;      // (an old X11 driver)
#endif
            QRhiGles2InitParams p;
            p.fallbackSurface = s.surface.get();
            d->rhi = QRhi::create(QRhi::OpenGLES2, &p);
            d->backend = "OpenGL";
            return d->rhi != nullptr;
        }
#endif
        return false;
    };
    for (const auto& name : backends()) {
        tried += (tried.empty() ? "" : ", ") + name;
        if (attempt(name)) break;
    }
    if (!d->rhi) throw std::runtime_error("no GPU through Qt's RHI (tried " + tried + ")");
    d->device = d->rhi->driverInfo().deviceName.toStdString();
    // a 3D texture's side: the RHI gives only the 2D limit; 2048 is what Metal and every desktop driver allow
    d->max_side = std::min<int64_t>(d->rhi->resourceLimit(QRhi::TextureSizeMax), 2048);
    std::string err;
    d->vs = bake(kVertex, QShader::VertexStage, err);
    if (err.empty()) d->fs = bake(kFragment, QShader::FragmentStage, err);
    if (!err.empty()) throw std::runtime_error(err);
    d->linear = d->rhi->newSampler(QRhiSampler::Linear, QRhiSampler::Linear, QRhiSampler::None, QRhiSampler::ClampToEdge,
                                   QRhiSampler::ClampToEdge, QRhiSampler::ClampToEdge);
    d->nearest = d->rhi->newSampler(QRhiSampler::Nearest, QRhiSampler::Nearest, QRhiSampler::None,
                                    QRhiSampler::ClampToEdge, QRhiSampler::ClampToEdge, QRhiSampler::ClampToEdge);
    d->ubuf = d->rhi->newBuffer(QRhiBuffer::Dynamic, QRhiBuffer::UniformBuffer, 512);
    d->lut = d->rhi->newTexture(QRhiTexture::RGBA32F, QSize(vol::kLevels, 1));
    if (!d->linear->create() || !d->nearest->create() || !d->ubuf->create() || !d->lut->create())
        throw std::runtime_error("the GPU could not make the volume's resources");
}

VolumeGpu::~VolumeGpu() = default;

VolumeGpu* VolumeGpu::get() {
    prepare();
    State& s = state();
    std::lock_guard<std::mutex> l(s.lock);
    if (s.gpu) return s.gpu.get();
    if (s.tried) return nullptr;
    s.tried = true;
    if (env_rhi() == "none") {
        s.why = "LAMINA_RHI=none";
        return nullptr;
    }
    if (!QGuiApplication::instance()) {
        s.why = "no Qt application";
        return nullptr;
    }
    try {
        s.gpu.reset(new VolumeGpu());
    } catch (const std::exception& e) {
        s.why = e.what();
    }
    return s.gpu.get();
}

bool VolumeGpu::built() { return true; }

std::string VolumeGpu::why_not() {
    State& s = state();
    std::lock_guard<std::mutex> l(s.lock);
    return s.why;
}

void VolumeGpu::give_up(const std::string& why) {
    State& s = state();
    std::lock_guard<std::mutex> l(s.lock);
    s.gpu.reset();
    s.tried = true;
    s.why = why;
}

void VolumeGpu::let_go() {
    State& s = state();
    std::lock_guard<std::mutex> l(s.lock);
    if (s.gpu) s.gpu.reset(), s.tried = false;
}

void VolumeGpu::shut() {
    State& s = state();
    std::lock_guard<std::mutex> l(s.lock);
    s.gpu.reset();
#ifdef LAMINA_RHI_VULKAN
    s.vk.reset();
#endif
    s.surface.reset();
    s.tried = true;
    s.why = "the application is closing";
}

std::string VolumeGpu::backend() const { return d->backend; }
std::string VolumeGpu::device() const { return d->device; }
int64_t VolumeGpu::max_side() const { return d->max_side; }
bool VolumeGpu::fits(const std::array<int64_t, 3>& shape) const {
    return *std::max_element(shape.begin(), shape.end()) <= d->max_side;
}
std::string VolumeGpu::key() const { return d->key; }

void VolumeGpu::begin_upload(std::shared_ptr<const vol::Prepared> p) {
    forget();
    if (!p) return;
    d->key = p->key;
    d->prepared = p;
    d->full.shape = p->shape;
    d->full.q = p->q;
    d->full.masked = !p->counts.empty() && p->counts[0] > 0;
    d->worker = std::thread([this, p] {
        try {
            std::array<int64_t, 3> nb{};
            auto occ = vol::occupancy(p->q->data(), p->shape, nb);
            std::shared_ptr<std::vector<uint8_t>> h;
            std::array<int64_t, 3> hnb{}, hs{};
            std::vector<uint8_t> hocc;
            bool hmask = false;
            if (*std::max_element(p->shape.begin(), p->shape.end()) >= vol::kMipFrom) {
                h = std::make_shared<std::vector<uint8_t>>(vol::mip_levels(*p, &d->progress));
                hs = vol::mip_shape(p->shape);
                hocc = vol::occupancy(h->data(), hs, hnb);
                hmask = std::find(h->begin(), h->end(), uint8_t(0)) != h->end();
            }
            std::lock_guard<std::mutex> l(d->made_lock);
            d->made_occ = std::move(occ), d->made_nb = nb;
            d->made_half = h, d->made_half_shape = hs, d->made_half_occ = std::move(hocc), d->made_half_nb = hnb;
            d->made_half_masked = hmask;
            d->made = true;
        } catch (const vol::Cancelled&) {
        } catch (const std::exception&) {
            std::lock_guard<std::mutex> l(d->made_lock);
            d->made = true;                  // no half; the blocks are missing too: upload_step says so
        }
    });
}

bool VolumeGpu::upload_step(double budget_s) {
    if (!d->full.q) return false;
    const auto t0 = std::chrono::steady_clock::now();
    auto spent = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto send_levels = [&](Level& lv) {      // true: all of them are there
        d->make_textures(lv);
        while (lv.sent < lv.shape[0]) {
            if (spent() > budget_s) return false;
            QRhiResourceUpdateBatch* u = d->rhi->nextResourceUpdateBatch();
            int64_t bytes = 0;
            d->send_layers(lv, u, bytes);
            d->submit(u);
        }
        return true;
    };
    bool made;
    {
        std::lock_guard<std::mutex> l(d->made_lock);
        made = d->made;
    }
    if (!made) {
        send_levels(d->full);
        return false;
    }
    if (d->worker.joinable()) d->worker.join();
    {
        std::lock_guard<std::mutex> l(d->made_lock);
        if (!d->full.occ_sent && d->full.occ.empty()) {
            if (d->made_occ.empty()) throw std::runtime_error("the volume's blocks could not be made");
            d->full.occ = std::move(d->made_occ), d->full.nb = d->made_nb;
            if (d->made_half) {
                d->half.q = d->made_half, d->half.shape = d->made_half_shape;
                d->half.occ = std::move(d->made_half_occ), d->half.nb = d->made_half_nb;
                d->half.masked = d->made_half_masked;
            }
        }
    }
    for (Level* lv : {&d->full, &d->half})
        if (lv->q && !lv->occ_sent) {
            QRhiResourceUpdateBatch* u = d->rhi->nextResourceUpdateBatch();
            d->send_blocks(*lv, u);
            d->submit(u);
        }
    return (!d->half.q || send_levels(d->half)) && send_levels(d->full);
}

bool VolumeGpu::ready(const std::string& key, bool half) const {
    return key == d->key && (half ? d->half : d->full).complete();
}

void VolumeGpu::forget() {
    d->stop_worker();
    const bool held = d->full.vol;
    if (d->scenes) d->scenes->forget_volume();
    d->full.clear(), d->half.clear();
    d->key.clear();
    d->prepared.reset();
    if (held) d->free_dropped();
}

int64_t VolumeGpu::held_bytes() const {
    return d->full.bytes() + d->half.bytes() + (d->scenes ? d->scenes->held_bytes() : 0);
}

void VolumeGpu::set_surfaces(const vol::Surfaces& s) {
    const bool region_same = s.region == d->surfaces.region && s.region_nb == d->surfaces.region_nb && d->regt;
    d->surfaces = s;
    if (!region_same) d->reg_dirty = true;
}

void VolumeGpu::set_table(const vol::MarchTable& t) {
    d->table = t;
    d->lut_dirty = true;
}

const vol::MarchParams& VolumeGpu::last_params() const { return d->last; }
double VolumeGpu::last_ms() const { return d->last_ms; }
const std::vector<uint8_t>* VolumeGpu::levels_of(bool half) const {
    const Level& l = half ? d->half : d->full;
    return l.q.get();
}
const std::vector<uint8_t>* VolumeGpu::blocks_of(bool half) const {
    const Level& l = half ? d->half : d->full;
    return l.occ_sent ? &l.occ : nullptr;
}
std::array<int64_t, 3> VolumeGpu::shape_of(bool half) const { return (half ? d->half : d->full).shape; }

QImage VolumeGpu::render(const view3d::Camera& cam, const view3d::V3& lo, const view3d::V3& hi, int width, int height,
                         bool half, bool shade, bool jitter, const std::atomic<bool>* stop) {
    const MetalPool pool;
    const auto t0 = std::chrono::steady_clock::now();
    Level& lv = half && d->half.complete() ? d->half : d->full;
    if (!lv.complete()) throw std::runtime_error("the volume is not on the GPU yet");
    if (d->table.rgba.size() != size_t(vol::kLevels)) throw std::runtime_error("the volume has no colours yet");
    width = std::max(width, 1), height = std::max(height, 1);
    QRhiResourceUpdateBatch* u = d->rhi->nextResourceUpdateBatch();
    if (d->reg_dirty || !d->regt) {          // the region's texture made again: the levels' bindings too
        const auto& S = d->surfaces;
        const bool on = !S.region.empty() && S.region_f > 0;
        const std::array<int64_t, 3> n = on ? S.region_nb : std::array<int64_t, 3>{1, 1, 1};
        std::vector<uint8_t> bytes(size_t(n[0] * n[1] * n[2]), 255);
        if (on)
            for (size_t i = 0; i < bytes.size() && i < S.region.size(); i++) bytes[i] = S.region[i] ? 255 : 0;
        delete d->full.srb, delete d->half.srb;
        d->full.srb = d->half.srb = nullptr;
        delete d->regt;
        d->regt = d->rhi->newTexture(QRhiTexture::R8, int(n[2]), int(n[1]), int(n[0]), 1, QRhiTexture::ThreeDimensional);
        if (!d->regt->create()) throw std::runtime_error("the GPU could not hold the surfaces' region");
        QList<QRhiTextureUploadEntry> entries;
        const int64_t layer = n[1] * n[2];
        for (int64_t z = 0; z < n[0]; z++) {
            QRhiTextureSubresourceUploadDescription sub(QByteArray(reinterpret_cast<const char*>(bytes.data() + z * layer), qsizetype(layer)));
            sub.setDataStride(quint32(n[2]));
            entries.append(QRhiTextureUploadEntry(int(z), 0, sub));
        }
        QRhiTextureUploadDescription desc;
        desc.setEntries(entries.cbegin(), entries.cend());
        u->uploadTexture(d->regt, desc);
        d->reg_dirty = false;
        if (d->pipeline) d->release_target();     // (its layout was made with the bindings before)
    }
    d->make_srb(lv);
    d->make_target(width, height, lv.srb);
    auto p = vol::march_params(cam, lo, hi, lv.shape, width, height, d->table, lv.masked, shade, jitter, &d->surfaces);
    p.debug = std::getenv("LAMINA_MARCH_DEBUG") != nullptr;
    // shells on: each sample's level from its 8 cells, exactly as the CPU (the hardware filter's 8-bit weights left
    // single-pixel holes on Apple GPUs); LAMINA_MARCH_FILTER: the hardware filter always, LAMINA_MARCH_EXACT: never
    const bool exact = std::getenv("LAMINA_MARCH_EXACT") != nullptr ||
                       (!p.surfaces.empty() && std::getenv("LAMINA_MARCH_FILTER") == nullptr);
    d->last = p;
    const auto& g = p.g;
    const float U[44] = {
        float(g.q0[0]), float(g.q0[1]), float(g.q0[2]), g.persp ? 1.0f : 0.0f,
        float(g.qx[0]), float(g.qx[1]), float(g.qx[2]), exact ? 1.0f : 0.0f,
        float(g.qy[0]), float(g.qy[1]), float(g.qy[2]), 0.0f,
        float(g.persp ? g.eye[0] : g.dir[0]), float(g.persp ? g.eye[1] : g.dir[1]), float(g.persp ? g.eye[2] : g.dir[2]), 0.0f,
        float(p.shape[0]), float(p.shape[1]), float(p.shape[2]), float(p.B),
        float(p.cell[0]), float(p.cell[1]), float(p.cell[2]), float(p.k),
        float(p.nb[0]), float(p.nb[1]), float(p.nb[2]), float(p.step),
        float(p.pxs[0]), float(p.pxs[1]), float(p.done), p.masked ? 1.0f : 0.0f,
        float(p.c0), float(p.c1), p.shade ? 1.0f : 0.0f, p.jitter ? 1.0f : 0.0f,
        float(p.surfaces.size()), p.region_f > 0 ? 1.0f : 0.0f, float(p.region_f), p.debug ? 1.0f : 0.0f,
        float(p.region_nb[0]), float(p.region_nb[1]), float(p.region_nb[2]), 0.0f,
    };
    float SL[8] = {}, SC[32] = {};
    for (size_t j = 0; j < p.surfaces.size() && j < 8; j++) {
        SL[j] = p.surfaces[j].level;
        for (int c = 0; c < 3; c++) SC[j * 4 + size_t(c)] = p.surfaces[j].rgb[c];
        SC[j * 4 + 3] = p.surfaces[j].alpha;
    }
    u->updateDynamicBuffer(d->ubuf, 0, sizeof(U), U);
    u->updateDynamicBuffer(d->ubuf, sizeof(U), sizeof(SL), SL);
    u->updateDynamicBuffer(d->ubuf, sizeof(U) + sizeof(SL), sizeof(SC), SC);
    d->send_colours(u);
    // in one piece, or in strips whose height follows their time: every pixel is drawn once, its ray the same either way
    QRhiReadbackResult rb;
    for (int y = 0, rows = stop ? std::max(height / 8, kStripRows) : height; y < height;) {
        if (stop && *stop && y > 0) throw vol::Cancelled();
        const auto t = std::chrono::steady_clock::now();
        const int n = std::min(rows, height - y);
        const MetalPool strip;
        QRhiCommandBuffer* cb = nullptr;
        if (d->rhi->beginOffscreenFrame(&cb) != QRhi::FrameOpSuccess) throw std::runtime_error("the GPU could not start a frame");
        cb->beginPass(y == 0 ? d->rt : d->rt_more, QColor(0, 0, 0, 0), {1.0f, 0}, y == 0 ? u : nullptr);
        cb->setGraphicsPipeline(d->pipeline);
        cb->setViewport({0, 0, float(width), float(height)});
        cb->setScissor({0, y, width, n});
        cb->setShaderResources(lv.srb);
        cb->draw(3);
        QRhiResourceUpdateBatch* r = nullptr;
        if (y + n == height) {
            r = d->rhi->nextResourceUpdateBatch();
            r->readBackTexture(QRhiReadbackDescription(d->target), &rb);
        }
        cb->endPass(r);
        if (d->rhi->endOffscreenFrame() != QRhi::FrameOpSuccess) throw std::runtime_error("the GPU could not finish a frame");
        const double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        rows = std::max(kStripRows, int(n * std::clamp(kStripMs / std::max(ms, 0.1), 0.25, 4.0)));
        y += n;
    }
    const qsizetype bpl = rb.data.size() / height;
    if (bpl < qsizetype(width) * 4) throw std::runtime_error("the GPU's picture could not be read back");
    QImage img(reinterpret_cast<const uchar*>(rb.data.constData()), width, height, bpl, QImage::Format_RGBA8888_Premultiplied);
    d->last_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return img.copy();
}

void VolumeGpu::set_scene(std::shared_ptr<const explore::scene::Scene> s) {
    const int64_t before = held_bytes();
    d->scene = std::move(s);
    if (d->scenes) d->scenes->set(d->scene);
    if (!d->scene && held_bytes() < before) d->free_dropped();
}

QImage VolumeGpu::render_scene(const view3d::Camera& cam, const view3d::V3& lo, const view3d::V3& hi, int width, int height,
                               bool half, bool shade, bool jitter, const std::array<float, 3>& background, bool quick, int layers,
                               const std::atomic<bool>* stop) {
    const MetalPool pool;
    const auto t0 = std::chrono::steady_clock::now();
    Level& lv = half && d->half.complete() ? d->half : d->full;
    if (!lv.complete()) throw std::runtime_error("the volume is not on the GPU yet");
    if (!d->scene || d->table.rgba.size() != size_t(vol::kLevels)) throw std::runtime_error("the preset is not on the GPU yet");
    width = std::max(width, 1), height = std::max(height, 1);
    if (d->lut_dirty) {
        QRhiResourceUpdateBatch* u = d->rhi->nextResourceUpdateBatch();
        d->send_colours(u);
        d->submit(u);
    }
    d->last = vol::march_params(cam, lo, hi, lv.shape, width, height, d->table, lv.masked, shade, jitter);
    const auto view = explore::scene::view_of(cam, *d->scene, width, height, background);
    try {
        if (!d->scenes) {
            d->scenes = std::make_unique<ScenePass>(d->rhi, d->shaders);
            d->scenes->set(d->scene);
        }
        const QImage img = d->scenes->draw({lv.vol, lv.occt, d->lut, d->linear, d->nearest}, d->last, view, width, height, quick,
                                           layers > 0 ? layers : quick ? kQuickLayers : kLayers, stop);
        d->last_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return img;
    } catch (const GpuLost&) {
        throw;
    } catch (const vol::Cancelled&) {
        throw;
    } catch (const std::exception& e) {
        d->scenes.reset();
        throw PresetFailed(e.what());
    }
}

bool VolumeGpu::warm_scene() { return d->shaders.compile_one(); }

void VolumeGpu::shrink_scene(int width, int height) {
    const int64_t before = held_bytes();
    if (d->scenes) d->scenes->drop_larger(width, height);
    if (held_bytes() < before) d->free_dropped();
}

#endif  // LAMINA_NO_RHI

}  // namespace lamina::app
