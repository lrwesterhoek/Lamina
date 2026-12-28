// The 3D presets' passes through Qt's RHI (scene_rhi.h).
//
// 1. what is solid: lines and balls, each a quad whose pixels meet their own ray with it; then the balls' glow
// 2. per layer of the translucent surfaces, nearest first (depth peeling): the triangles behind the layer before, the
//    nearest kept; then the volume's samples between the two layers and the layer itself go under the picture so far
// 3. the samples behind the last layer, and what is solid
// A place along the ray (t, scene3d.h's View) is kept as v = 1 - z, z the depth buffer's: 1 the near end, 0 nothing there.
#include "scene_rhi.h"

#include <QtGui/qtguiglobal.h>
#ifndef LAMINA_NO_RHI
#include <rhi/qrhi.h>
#include <rhi/qshaderbaker.h>
#endif

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace lamina::app {

namespace scene = explore::scene;
namespace vol = explore::vol;

#ifdef LAMINA_NO_RHI
struct SceneShaders::Impl {};
SceneShaders::SceneShaders() = default;
SceneShaders::~SceneShaders() = default;
bool SceneShaders::compile_one() { return false; }
struct ScenePass::Impl {};
ScenePass::ScenePass(QRhi*, SceneShaders&) { throw std::runtime_error("this build's Qt has no RHI headers"); }
ScenePass::~ScenePass() = default;
void ScenePass::set(std::shared_ptr<const scene::Scene>) {}
void ScenePass::forget_volume() {}
void ScenePass::drop_larger(int, int) {}
QImage ScenePass::draw(const Volume&, const vol::MarchParams&, const scene::View&, int, int, bool, int, const std::atomic<bool>*) {
    return {};
}
int64_t ScenePass::held_bytes() const { return 0; }
#else

namespace {

const char* kCommon = R"(
layout(std140, binding = 0) uniform Numbers {
    vec4 X, Y, W, T;            // a place's picture x and y (times w), w, and t along its ray
    vec4 q0, qx, qy, eye;       // the ray under a picture point; eye.w: perspective
    vec4 light, fog, back;      // scene3d.h's View
    vec4 size;                  // the picture's pixels; z: -1 where its rows run against the clip space's; w: a glow's reach
    vec4 shape;                 // the volume's cells; w: a block's side
    vec4 cell;                  // Mpc per cell; w: step / reference thickness
    vec4 nb;                    // its blocks; w: the step (Mpc)
    vec4 opts;                  // the transparent levels c0..c1; z: shade; w: jitter
    vec4 more;                  // x: opaque enough; y: masked
} u;
)";

const char* kVertexCommon = R"(
vec4 onto(vec2 p, float w) {    // a picture place (pixels times w)
    return vec4(2.0 * p.x / u.size.x - w, u.size.z * (2.0 * p.y / u.size.y - w), 0.5 * w, w);
}
// a shape's place on the picture and its reach there (pixels): r Mpc around P
bool reach(vec3 P, float r, out vec2 p, out float e) {
    vec4 h = vec4(P, 1.0);
    bool persp = u.eye.w > 0.5;
    float w = dot(u.W, h);
    p = vec2(dot(u.X, h), dot(u.Y, h)) / w;
    float near = persp ? dot(u.T, h) - r * length(u.T.xyz) : 1.0;
    e = near > 1e-3 ? 1.3 * r / (u.fog.w * near) + 2.0 : 1e6;
    e = min(e, 4.0 * max(u.size.x, u.size.y));
    return w > (persp ? 1e-6 : 0.0);
}
)";

const char* kFragmentCommon = R"(
float kept(float t) { return clamp(0.96 - 0.92 * (t - u.fog.x) / (u.fog.y - u.fog.x), 1e-6, 0.999999); }
float place(float v) { return u.fog.x + (0.96 - v) / 0.92 * (u.fog.y - u.fog.x); }
void ray(out vec3 O, out vec3 D) {
    vec3 Q = u.q0.xyz + gl_FragCoord.x * u.qx.xyz + gl_FragCoord.y * u.qy.xyz;   // row 0 is the picture's top row
    bool persp = u.eye.w > 0.5;
    O = persp ? u.eye.xyz : Q;
    D = persp ? Q - u.eye.xyz : u.eye.xyz;
}
vec3 fogged(vec3 c, float t) { return mix(c, u.back.rgb, u.fog.z * clamp((t - u.fog.x) / (u.fog.y - u.fog.x), 0.0, 1.0)); }
)";

const char* kLineVertex = R"(
layout(location = 0) in vec3 a;
layout(location = 1) in vec3 b;
layout(location = 2) in vec4 ca;
layout(location = 3) in vec4 cb;
layout(location = 0) flat out vec3 fa;
layout(location = 1) flat out vec3 fb;
layout(location = 2) flat out vec4 fca;
layout(location = 3) flat out vec4 fcb;
void main() {
    float r = ca.a * 63.75 * u.light.w, ea, eb;
    vec2 pa, pb;
    bool ok = reach(a, max(r, u.fog.w), pa, ea);
    ok = reach(b, max(r, u.fog.w), pb, eb) && ok;
    vec2 along = pb - pa;
    float l = length(along);
    along = l > 1e-4 ? along / l : vec2(1.0, 0.0);
    vec2 side = vec2(-along.y, along.x) * max(ea, eb) * ((gl_VertexIndex & 1) == 0 ? -1.0 : 1.0);
    vec2 p = (gl_VertexIndex < 2 ? pa - ea * along : pb + eb * along) + side;
    fa = a; fb = b; fca = ca; fcb = cb;
    gl_Position = ok ? onto(p, 1.0) : vec4(2.0, 2.0, 0.5, 1.0);
}
)";
const char* kLineFragment = R"(
layout(location = 0) flat in vec3 fa;
layout(location = 1) flat in vec3 fb;
layout(location = 2) flat in vec4 fca;
layout(location = 3) flat in vec4 fcb;
layout(location = 0) out vec4 colour;
layout(location = 1) out vec4 at;
void main() {                                  // draw_cpu's lines
    vec3 O, D;
    ray(O, D);
    float len = length(D);
    vec3 d = D / len, ba = fb - fa, oa = O - fa;
    float bb = dot(ba, ba), bd = dot(ba, d), bo = dot(ba, oa), od = dot(d, oa), den = bb - bd * bd;
    float w = den > 1e-12 * max(bb, 1e-30) ? clamp((bo - bd * od) / den, 0.0, 1.0) : 0.0;
    float along = w * bd - od;
    if (u.eye.w > 0.5 && along <= 0.0) discard;
    vec3 off = oa + along * d - w * ba;
    float size = u.eye.w > 0.5 ? u.fog.w * along / len : u.fog.w;
    float r = max(fca.a * 63.75 * u.light.w, 0.5 * size), off2 = dot(off, off);
    if (off2 >= r * r) discard;
    float z = sqrt(1.0 - off2 / (r * r)), t = (along - r * z) / len, v = kept(t);
    colour = vec4(fogged(mix(fca.rgb, fcb.rgb, w) * (0.45 + 0.55 * z), t), 1.0);
    at = vec4(v);
    gl_FragDepth = 1.0 - v;
}
)";
const char* kBallVertex = R"(
layout(location = 0) in vec4 ball;
layout(location = 1) in vec4 c;
layout(location = 0) flat out vec4 fball;
layout(location = 1) flat out vec4 fc;
void main() {
    float r = max(ball.w, u.back.w), e;
#ifdef GLOW
    r *= u.size.w;
#endif
    vec2 p;
    bool ok = reach(ball.xyz, r, p, e);
#ifdef GLOW
    ok = ok && c.a > 0.0;
#endif
    p += e * vec2((gl_VertexIndex & 1) == 0 ? -1.0 : 1.0, gl_VertexIndex < 2 ? -1.0 : 1.0);
    fball = vec4(ball.xyz, r); fc = c;
    gl_Position = ok ? onto(p, 1.0) : vec4(2.0, 2.0, 0.5, 1.0);
}
)";
const char* kBallFragment = R"(
layout(location = 0) flat in vec4 fball;
layout(location = 1) flat in vec4 fc;
layout(location = 0) out vec4 colour;
layout(location = 1) out vec4 at;
void main() {                                  // draw_cpu's balls
    vec3 O, D;
    ray(O, D);
    float len = length(D);
    vec3 d = D / len, oc = O - fball.xyz;
    float h = dot(oc, d), r = fball.w;
    vec3 off = oc - h * d;
#ifdef GLOW
    float r2 = dot(off, off) / (r * r), t = -h / len;
    if ((u.eye.w > 0.5 && h >= 0.0) || r2 >= 1.0) discard;
    float a = fc.a * (exp(-4.5 * r2) - 0.011109);
    colour = vec4(fogged(fc.rgb, t) * a, a);
    at = vec4(0.0);                            // nothing solid (blended as the colour where a GPU has one blending for all)
#else
    float deep = r * r - dot(off, off);
    if (deep <= 0.0) discard;
    float along = -h - sqrt(deep), t = along / len;
    if (u.eye.w > 0.5 && along <= 0.0) discard;
    vec3 n = (off - sqrt(deep) * d) / r;
    float nl = max(0.0, dot(n, u.light.xyz));
    colour = vec4(fogged(min(vec3(1.0), fc.rgb * (0.35 + 0.65 * nl) + 0.35 * pow(nl, 50.0)), t), 1.0);
    at = vec4(kept(t));
#endif
    gl_FragDepth = 1.0 - kept(t);
}
)";
const char* kMeshVertex = R"(
layout(location = 0) in vec3 x;
layout(location = 1) in vec4 n;
layout(location = 2) in vec4 c;
layout(location = 0) out vec3 P;
layout(location = 1) out vec4 N;
layout(location = 2) out vec4 C;
void main() {
    vec4 h = vec4(x, 1.0);
    P = x; N = vec4(2.0 * n.xyz - 1.0, n.w); C = c;
    gl_Position = onto(vec2(dot(u.X, h), dot(u.Y, h)), dot(u.W, h));
}
)";
const char* kMeshFragment = R"(
layout(location = 0) in vec3 P;
layout(location = 1) in vec4 N;
layout(location = 2) in vec4 C;
layout(location = 0) out vec4 colour;
layout(location = 1) out vec4 at;
layout(binding = 1) uniform sampler2D before;   // the layer before
layout(binding = 2) uniform sampler2D solid;
void main() {                                  // draw_cpu's surfaces
    float t = dot(u.T, vec4(P, 1.0)), v = kept(t);
    ivec2 px = ivec2(gl_FragCoord.xy);
    if (v >= texelFetch(before, px, 0).r || v <= texelFetch(solid, px, 0).r) discard;
    vec3 d = u.eye.w > 0.5 ? normalize(P - u.eye.xyz) : u.eye.xyz;
    float nn = length(N.xyz);
    vec3 n = nn > 1e-10 ? N.xyz / nn : vec3(0.0, 0.0, 1.0), c = C.rgb;
    float a = C.a, nl = abs(dot(n, u.light.xyz)), edge = 1.0 - min(1.0, abs(dot(n, d)));
    if (N.w > 0.5) {
        a *= 0.10 + 0.90 * pow(edge, 2.2);
    } else {
        c = min(vec3(1.0), c * (0.30 + 0.70 * nl) + 0.18 * pow(nl, 40.0));
        a = min(0.98, a * (1.0 + 1.6 * edge * edge * edge));
    }
    colour = vec4(fogged(c, t) * a, a);
    at = vec4(v);
    gl_FragDepth = 1.0 - v;
}
)";
const char* kFullVertex = R"(
void main() {                                  // one triangle covering the picture
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(2.0 * p - 1.0, 0.5, 1.0);
}
)";
// volume_rhi.cc's march (without its contours) from the layer before to this one, then this one
const char* kSlabFragment = R"(
layout(location = 0) out vec4 frag;
layout(binding = 1) uniform sampler2D before;   // the layer before
layout(binding = 2) uniform sampler2D solid;
layout(binding = 3) uniform sampler2D here;     // this layer: its place and colour
layout(binding = 4) uniform sampler2D layer;
layout(binding = 5) uniform sampler2D sofar;    // the picture so far
layout(binding = 6) uniform sampler3D vol;      // levels / 255 (r) and, masked, 1 where a cell has a value (g)
layout(binding = 7) uniform sampler3D occ;      // per block its largest and smallest non-zero level
layout(binding = 8) uniform sampler2D lut;
float levelAt(vec3 P, vec3 inv, out float g) {
    vec2 s = textureLod(vol, P.zyx * inv, 0.0).rg;
    g = u.more.y > 0.5 ? s.g : 1.0;
    return g > 0.002 ? clamp(255.0 * s.r / g, 0.0, 255.0) : 0.0;
}
uint hash2(uint x, uint y) {
    uint h = (x * 73856093u) ^ (y * 19349663u);
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return h;
}
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec4 acc = texelFetch(sofar, px, 0);
    float v0 = texelFetch(before, px, 0).r, v1 = texelFetch(here, px, 0).r;
    if (v1 <= 0.0) v1 = texelFetch(solid, px, 0).r;
    vec3 O, D;
    ray(O, D);
    float len = length(D);
    O /= u.cell.xyz;
    vec3 L = D / len, R = D / u.cell.xyz, m = u.shape.xyz;
    float t0 = u.eye.w > 0.5 ? 0.0 : -3.0e38, t1 = v1 > 0.0 ? place(v1) : 3.0e38;
    bool any = v0 > 0.0 && acc.a < u.more.x;     // (v0 0: marched to the end already)
    for (int b = 0; b < 3; ++b) {
        if (abs(R[b]) < 1e-30) {
            any = any && O[b] >= 0.0 && O[b] <= m[b];
        } else {
            float p = -O[b] / R[b], q = (m[b] - O[b]) / R[b];
            t0 = max(t0, min(p, q));
            t1 = min(t1, max(p, q));
        }
    }
    float dt = u.nb.w / len;
    float jit = u.opts.w > 0.5 ? float(hash2(uint(px.x), uint(px.y)) >> 8) * (1.0 / 16777216.0) : 0.0;
    if (any && t0 < t1) {
        int n0 = int(ceil(t0 / dt - jit)), n1 = int(floor(t1 / dt - jit));
        if (v0 < 1.0) n0 = max(n0, int(floor(max(place(v0), t0 - dt) / dt - jit)) + 1);
        n1 = min(n1, n0 + (1 << 20));
        vec3 inv = 1.0 / m.zyx;
        float B = u.shape.w, k = u.cell.w, c0 = u.opts.x, c1 = u.opts.y;
        ivec3 nbi = ivec3(u.nb.xyz), cur = ivec3(-1);
        for (int n = n0; n <= n1; ++n) {
            float t = (float(n) + jit) * dt;
            vec3 P = O + t * R;
            ivec3 b = clamp(ivec3(floor(P / B)), ivec3(0), nbi - 1);
            if (b != cur) {                      // a new block: only transparent levels in it? then past it
                cur = b;
                vec2 mm = texelFetch(occ, b.zyx, 0).rg * 255.0;
                if (mm.x < 0.5 || (mm.y >= c0 - 0.5 && mm.x <= c1 + 0.5)) {
                    float tx = t1 + dt;
                    for (int a = 0; a < 3; ++a) {
                        if (abs(R[a]) <= 1e-30) continue;
                        float face = R[a] > 0.0 ? min(float(b[a] + 1) * B, m[a]) : float(b[a]) * B;
                        tx = min(tx, (face - O[a]) / R[a]);
                    }
                    n = max(n + 1, int(ceil(tx / dt - jit))) - 1;
                    continue;
                }
            }
            float g, lv = levelAt(P, inv, g);
            if (g <= 0.002) continue;
            int i0 = int(lv), i1 = min(i0 + 1, 255);
            vec4 e0 = texelFetch(lut, ivec2(i0, 0), 0), e1 = texelFetch(lut, ivec2(i1, 0), 0);
            vec4 e = e0 + (lv - float(i0)) * (e1 - e0);
            if (e.a <= 0.0) continue;
            float a = e.a >= 1.0 ? 1.0 : 1.0 - pow(1.0 - e.a, k);
            float sh = 1.0;
            if (u.opts.z > 0.5) {
                float gg;
                vec3 gr = vec3(levelAt(P + vec3(1.0, 0.0, 0.0), inv, gg) - levelAt(P - vec3(1.0, 0.0, 0.0), inv, gg),
                               levelAt(P + vec3(0.0, 1.0, 0.0), inv, gg) - levelAt(P - vec3(0.0, 1.0, 0.0), inv, gg),
                               levelAt(P + vec3(0.0, 0.0, 1.0), inv, gg) - levelAt(P - vec3(0.0, 0.0, 1.0), inv, gg)) / u.cell.xyz;
                float steep = length(gr);
                if (steep > 1e-6) sh = 0.35 + 0.65 * abs(dot(gr, L) / steep);
            }
            float keep = (1.0 - acc.a) * a * g;
            acc += vec4(keep * fogged(e.rgb * sh, t), keep);
            if (acc.a >= u.more.x) break;
        }
    }
    frag = acc + (1.0 - acc.a) * texelFetch(layer, px, 0);
}
)";

QShader bake(const std::string& body, QShader::Stage stage, const char* defines = "") {
    QShaderBaker b;
    b.setGeneratedShaderVariants({QShader::StandardShader});
    b.setGeneratedShaders({{QShader::SpirvShader, 100}, {QShader::GlslShader, 330}, {QShader::MslShader, 12},
                           {QShader::HlslShader, 50}});
    const std::string src = std::string("#version 440\n") + defines + kCommon +
                            (stage == QShader::VertexStage ? kVertexCommon : kFragmentCommon) + body;
    b.setSourceString(QByteArray::fromStdString(src), stage);
    QShader s = b.bake();
    if (!s.isValid()) throw std::runtime_error("a preset's shader did not compile: " + b.errorMessage().toStdString());
    return s;
}

constexpr int kFrameLayers = 4;                  // layers per GPU frame: a slow GPU's driver stops a long one
constexpr int kStopLayers = 2;                   // ... of a picture that may be given up between two frames

template <class T>
using Own = std::unique_ptr<T>;
template <class T>
T* made(T* r, const char* what) {
    if (!r->create()) {
        delete r;
        throw std::runtime_error(std::string("the GPU could not make the preset's ") + what);
    }
    return r;
}
}  // namespace

struct SceneShaders::Impl {
    enum { line_v, line_f, ball_v, ball_f, glow_v, glow_f, mesh_v, mesh_f, full_v, slab_f, count };
    QShader made[count];
    int n = 0;
    void next() {
        struct Source {
            const char* body;
            QShader::Stage stage;
            const char* defines;
        };
        static const Source sources[count] = {
            {kLineVertex, QShader::VertexStage, ""}, {kLineFragment, QShader::FragmentStage, ""},
            {kBallVertex, QShader::VertexStage, ""}, {kBallFragment, QShader::FragmentStage, ""},
            {kBallVertex, QShader::VertexStage, "#define GLOW\n"}, {kBallFragment, QShader::FragmentStage, "#define GLOW\n"},
            {kMeshVertex, QShader::VertexStage, ""}, {kMeshFragment, QShader::FragmentStage, ""},
            {kFullVertex, QShader::VertexStage, ""}, {kSlabFragment, QShader::FragmentStage, ""}};
        made[n] = bake(sources[n].body, sources[n].stage, sources[n].defines);
        n++;
    }
};
SceneShaders::SceneShaders() : d(std::make_unique<Impl>()) {}
SceneShaders::~SceneShaders() = default;
bool SceneShaders::compile_one() {
    if (d->n < Impl::count) d->next();
    return d->n < Impl::count;
}

struct ScenePass::Impl {
    QRhi* rhi;
    QShader line_v, line_f, ball_v, ball_f, glow_v, glow_f, mesh_v, mesh_f, full_v, slab_f;
    Own<QRhiBuffer> numbers;
    Own<QRhiSampler> nearest;

    std::shared_ptr<const scene::Scene> scene;
    bool sent = false;
    Own<QRhiBuffer> corners[2], tri[2], lines, balls;         // [1]: the quick mesh
    quint32 n_tri[2] = {0, 0};
    int64_t bytes = 0;

    // the pictures (one size) and what draws into them
    QSize size;
    // (the depth a texture: as a render buffer Metal keeps it in the tiles only, and a pass of millions of triangles, which it
    // has to split, is then given up without a word)
    Own<QRhiTexture> depth;
    Own<QRhiTexture> solid, solid_at, layer, layer_at[2], sofar[2], out;
    Own<QRhiTextureRenderTarget> to_solid, to_layer[2], to_sofar[2], to_out;
    Own<QRhiRenderPassDescriptor> rp_solid, rp_layer, rp_sofar, rp_out;
    Own<QRhiShaderResourceBindings> b_line, b_ball, b_glow, b_mesh[2], b_slab[2], b_last[2];
    Own<QRhiGraphicsPipeline> p_line, p_ball, p_glow, p_mesh, p_slab, p_last;
    Volume volume;

    Impl(QRhi* r, SceneShaders& shaders) : rhi(r) {
        for (const auto f : {QRhiTexture::RGBA16F, QRhiTexture::R32F, QRhiTexture::D32F})
            if (!rhi->isTextureFormatSupported(f, QRhiTexture::RenderTarget)) throw std::runtime_error("the GPU cannot draw the presets");
        if (!rhi->isFeatureSupported(QRhi::Instancing)) throw std::runtime_error("the GPU cannot draw the presets");
        while (shaders.compile_one()) {
        }
        using S = SceneShaders::Impl;
        const auto& s = shaders.d->made;
        line_v = s[S::line_v], line_f = s[S::line_f], ball_v = s[S::ball_v], ball_f = s[S::ball_f], glow_v = s[S::glow_v];
        glow_f = s[S::glow_f], mesh_v = s[S::mesh_v], mesh_f = s[S::mesh_f], full_v = s[S::full_v], slab_f = s[S::slab_f];
        numbers.reset(made(rhi->newBuffer(QRhiBuffer::Dynamic, QRhiBuffer::UniformBuffer, 17 * 16), "numbers"));
        nearest.reset(made(rhi->newSampler(QRhiSampler::Nearest, QRhiSampler::Nearest, QRhiSampler::None, QRhiSampler::ClampToEdge,
                                           QRhiSampler::ClampToEdge), "sampler"));
    }

    void forget_volume() {
        for (int i = 0; i < 2; i++) b_slab[i].reset(), b_last[i].reset();
        volume = {};
    }
    void drop_pictures() {
        forget_volume();
        p_slab.reset(), p_last.reset();
        p_line.reset(), p_ball.reset(), p_glow.reset(), p_mesh.reset();
        b_line.reset(), b_ball.reset(), b_glow.reset(), b_mesh[0].reset(), b_mesh[1].reset();
        to_solid.reset(), to_out.reset();
        for (int i = 0; i < 2; i++) to_layer[i].reset(), to_sofar[i].reset();
        rp_solid.reset(), rp_layer.reset(), rp_sofar.reset(), rp_out.reset();
        solid.reset(), solid_at.reset(), layer.reset(), out.reset(), depth.reset();
        for (int i = 0; i < 2; i++) layer_at[i].reset(), sofar[i].reset();
        size = QSize();
    }
    void drop_shapes() {
        for (int i = 0; i < 2; i++) corners[i].reset(), tri[i].reset(), n_tri[i] = 0;
        lines.reset(), balls.reset();
        bytes = 0, sent = false;
    }

    template <class T>
    Own<QRhiBuffer> buffer(const std::vector<T>& v, QRhiBuffer::UsageFlags use, QRhiResourceUpdateBatch* u) {
        if (v.empty()) return nullptr;
        const size_t n = v.size() * sizeof(T);
        if (n > size_t(1) << 31) throw std::runtime_error("the preset's shapes are too many for the GPU");
        Own<QRhiBuffer> b(made(rhi->newBuffer(QRhiBuffer::Immutable, use, quint32(n)), "shapes"));
        u->uploadStaticBuffer(b.get(), v.data());
        bytes += int64_t(n);
        return b;
    }
    void send_shapes(QRhiResourceUpdateBatch* u) {
        if (sent || !scene) return;
        for (int i = 0; i < 2; i++) {
            const scene::Mesh& m = i ? scene->quick : scene->mesh;
            corners[i] = buffer(m.corners, QRhiBuffer::VertexBuffer, u);
            tri[i] = buffer(m.tri, QRhiBuffer::IndexBuffer, u);
            n_tri[i] = quint32(m.tri.size());
        }
        lines = buffer(scene->lines, QRhiBuffer::VertexBuffer, u);
        balls = buffer(scene->balls, QRhiBuffer::VertexBuffer, u);
        sent = true;
    }

    Own<QRhiTexture> picture(QRhiTexture::Format f, QRhiTexture::Flags more = {}) {
        return Own<QRhiTexture>(made(rhi->newTexture(f, size, 1, QRhiTexture::RenderTarget | more), "pictures"));
    }
    Own<QRhiTextureRenderTarget> target(std::initializer_list<QRhiTexture*> t, bool with_depth, Own<QRhiRenderPassDescriptor>& rp) {
        QRhiTextureRenderTargetDescription desc;
        QList<QRhiColorAttachment> c;
        for (QRhiTexture* x : t) c.append(QRhiColorAttachment(x));
        desc.setColorAttachments(c.cbegin(), c.cend());
        if (with_depth) desc.setDepthTexture(depth.get());
        Own<QRhiTextureRenderTarget> r(rhi->newTextureRenderTarget(desc));
        if (!rp) rp.reset(r->newCompatibleRenderPassDescriptor());
        r->setRenderPassDescriptor(rp.get());
        return Own<QRhiTextureRenderTarget>(made(r.release(), "pictures"));
    }
    QRhiShaderResourceBinding uniforms() const {
        return QRhiShaderResourceBinding::uniformBuffer(0, QRhiShaderResourceBinding::VertexStage | QRhiShaderResourceBinding::FragmentStage,
                                                        numbers.get());
    }
    QRhiShaderResourceBinding sampled(int at, QRhiTexture* t, QRhiSampler* s = nullptr) const {
        return QRhiShaderResourceBinding::sampledTexture(at, QRhiShaderResourceBinding::FragmentStage, t, s ? s : nearest.get());
    }
    Own<QRhiShaderResourceBindings> bindings(std::initializer_list<QRhiShaderResourceBinding> l) {
        Own<QRhiShaderResourceBindings> b(rhi->newShaderResourceBindings());
        b->setBindings(l);
        return Own<QRhiShaderResourceBindings>(made(b.release(), "bindings"));
    }
    struct Shape {
        QList<QRhiVertexInputAttribute> attributes;
        quint32 stride = 0;
        bool each = false;                       // one per instance, a quad of four corners
        int colours = 1;
        bool depth = false, glow = false;
    };
    Own<QRhiGraphicsPipeline> pipeline(const QShader& v, const QShader& f, const Shape& s, QRhiShaderResourceBindings* b,
                                       QRhiRenderPassDescriptor* rp) {
        Own<QRhiGraphicsPipeline> p(rhi->newGraphicsPipeline());
        p->setShaderStages({{QRhiShaderStage::Vertex, v}, {QRhiShaderStage::Fragment, f}});
        QRhiVertexInputLayout in;
        if (s.stride) {
            in.setBindings({QRhiVertexInputBinding(s.stride, s.each ? QRhiVertexInputBinding::PerInstance : QRhiVertexInputBinding::PerVertex)});
            in.setAttributes(s.attributes.cbegin(), s.attributes.cend());
        }
        p->setVertexInputLayout(in);
        if (s.each) p->setTopology(QRhiGraphicsPipeline::TriangleStrip);
        p->setDepthTest(s.depth), p->setDepthWrite(s.depth && !s.glow), p->setDepthOp(QRhiGraphicsPipeline::Less);
        QList<QRhiGraphicsPipeline::TargetBlend> blend(s.colours);
        if (s.glow) {
            blend[0].enable = true;              // (premultiplied, over what is behind)
            blend[1].colorWrite = {};
        }
        p->setTargetBlends(blend.cbegin(), blend.cend());
        p->setShaderResourceBindings(b);
        p->setRenderPassDescriptor(rp);
        return Own<QRhiGraphicsPipeline>(made(p.release(), "shaders"));
    }

    std::array<QRhiTexture*, 9> pictures() const {
        return {depth.get(), solid.get(), solid_at.get(), layer.get(), layer_at[0].get(), layer_at[1].get(), sofar[0].get(), sofar[1].get(), out.get()};
    }
    std::array<QRhiTextureRenderTarget*, 6> targets() const {
        return {to_solid.get(), to_layer[0].get(), to_layer[1].get(), to_sofar[0].get(), to_sofar[1].get(), to_out.get()};
    }
    // the same pictures at another size (every size a turning view tries): what draws into them stays
    bool resize(const QSize& to) {
        size = to;
        bool ok = true;
        for (auto* t : pictures()) t->setPixelSize(to), ok = ok && t->create();
        for (auto* t : targets()) ok = ok && t->create();
        return ok;
    }
    // their memory given back; the next picture's size makes them anew
    void empty_pictures() {
        if (!to_out) return;
        for (auto* t : targets()) t->destroy();
        for (auto* t : pictures()) t->destroy();
        size = QSize();
    }
    void make_pictures(int w, int h) {
        if (size == QSize(w, h)) return;
        if (to_out && resize(QSize(w, h))) return;
        drop_pictures();
        size = QSize(w, h);
        try {
            depth = picture(QRhiTexture::D32F);
            solid = picture(QRhiTexture::RGBA16F), solid_at = picture(QRhiTexture::R32F), layer = picture(QRhiTexture::RGBA16F);
            for (int i = 0; i < 2; i++) layer_at[i] = picture(QRhiTexture::R32F), sofar[i] = picture(QRhiTexture::RGBA16F);
            out = picture(QRhiTexture::RGBA8, QRhiTexture::UsedAsTransferSource);
            to_solid = target({solid.get(), solid_at.get()}, true, rp_solid);
            for (int i = 0; i < 2; i++) {
                to_layer[i] = target({layer.get(), layer_at[i].get()}, true, rp_layer);
                to_sofar[i] = target({sofar[i].get()}, false, rp_sofar);
            }
            to_out = target({out.get()}, false, rp_out);
            // (one each: OpenGL sends the numbers to a program only when its bindings are not the last ones)
            b_line = bindings({uniforms()}), b_ball = bindings({uniforms()}), b_glow = bindings({uniforms()});
            for (int i = 0; i < 2; i++)
                b_mesh[i] = bindings({uniforms(), sampled(1, layer_at[1 - i].get()), sampled(2, solid_at.get())});
            using A = QRhiVertexInputAttribute;
            Shape line{{A(0, 0, A::Float3, 0), A(0, 1, A::Float3, 12), A(0, 2, A::UNormByte4, 24), A(0, 3, A::UNormByte4, 28)}, 32, true, 2, true};
            Shape ball{{A(0, 0, A::Float4, 0), A(0, 1, A::UNormByte4, 16)}, 20, true, 2, true};
            Shape mesh{{A(0, 0, A::Float3, 0), A(0, 1, A::UNormByte4, 12), A(0, 2, A::UNormByte4, 16)}, 20, false, 2, true};
            p_line = pipeline(line_v, line_f, line, b_line.get(), rp_solid.get());
            p_ball = pipeline(ball_v, ball_f, ball, b_ball.get(), rp_solid.get());
            ball.glow = true;
            p_glow = pipeline(glow_v, glow_f, ball, b_glow.get(), rp_solid.get());
            p_mesh = pipeline(mesh_v, mesh_f, mesh, b_mesh[0].get(), rp_layer.get());
        } catch (...) {
            drop_pictures();
            throw;
        }
    }
    void bind_volume(const Volume& v) {
        if (v.levels == volume.levels && v.blocks == volume.blocks && b_last[1]) return;
        forget_volume();
        for (int i = 0; i < 2; i++) {            // layer i goes from sofar[1 - i] into sofar[i]; the last step reads sofar[1 - i]
            auto slab = [&](QRhiTexture* at, QRhiTexture* colour) {
                return bindings({uniforms(), sampled(1, layer_at[1 - i].get()), sampled(2, solid_at.get()), sampled(3, at), sampled(4, colour),
                                 sampled(5, sofar[1 - i].get()), sampled(6, v.levels, v.linear), sampled(7, v.blocks), sampled(8, v.colours)});
            };
            b_slab[i] = slab(layer_at[i].get(), layer.get());
            b_last[i] = slab(solid_at.get(), solid.get());
        }
        if (!p_slab) p_slab = pipeline(full_v, slab_f, {}, b_slab[0].get(), rp_sofar.get());
        if (!p_last) p_last = pipeline(full_v, slab_f, {}, b_last[0].get(), rp_out.get());
        volume = v;
    }
};

ScenePass::ScenePass(QRhi* rhi, SceneShaders& shaders) : d(std::make_unique<Impl>(rhi, shaders)) {}
ScenePass::~ScenePass() { d->drop_pictures(); }

void ScenePass::set(std::shared_ptr<const scene::Scene> s) {
    if (s == d->scene) return;
    d->drop_shapes();
    if (!s) d->drop_pictures();
    d->scene = std::move(s);
}
void ScenePass::forget_volume() { d->forget_volume(); }
void ScenePass::drop_larger(int width, int height) {
    if (int64_t(d->size.width()) * d->size.height() > int64_t(width) * height) d->empty_pictures();
}
int64_t ScenePass::held_bytes() const {
    return d->bytes + (d->size.isEmpty() ? 0 : int64_t(d->size.width()) * d->size.height() * 52);      // (bytes a pixel of all the pictures)
}

QImage ScenePass::draw(const Volume& v, const vol::MarchParams& p, const scene::View& view, int width, int height, bool quick, int layers,
                       const std::atomic<bool>* stop) {
    QRhi* rhi = d->rhi;
    d->make_pictures(width, height);
    d->bind_volume(v);
    float U[68];
    static_assert(sizeof(scene::View) == 44 * sizeof(float));
    std::memcpy(U, &view, sizeof view);
    const float more[24] = {
        float(width), float(height), rhi->isYUpInNDC() != rhi->isYUpInFramebuffer() ? -1.f : 1.f, scene::kGlow,
        float(p.shape[0]), float(p.shape[1]), float(p.shape[2]), float(p.B),
        float(p.cell[0]), float(p.cell[1]), float(p.cell[2]), float(p.k),
        float(p.nb[0]), float(p.nb[1]), float(p.nb[2]), float(p.step),
        float(p.c0), float(p.c1), p.shade ? 1.f : 0.f, p.jitter ? 1.f : 0.f,
        float(p.done), p.masked ? 1.f : 0.f, 0.f, 0.f,
    };
    std::memcpy(U + 44, more, sizeof more);

    QRhiCommandBuffer* cb = nullptr;
    auto begin = [&] {
        if (rhi->beginOffscreenFrame(&cb) != QRhi::FrameOpSuccess) throw GpuLost("the GPU could not start a frame");
    };
    auto end = [&] {
        if (rhi->endOffscreenFrame() != QRhi::FrameOpSuccess) throw GpuLost("the GPU could not finish a frame");
    };
    const QRhiDepthStencilClearValue far(1.0f, 0);
    const QRhiViewport whole(0, 0, float(width), float(height));
    QRhiResourceUpdateBatch* u = rhi->nextResourceUpdateBatch();
    u->updateDynamicBuffer(d->numbers.get(), 0, sizeof U, U);
    try {
        d->send_shapes(u);
        begin();
    } catch (...) {
        u->release();
        throw;
    }
    // 1. what is solid
    cb->beginPass(d->to_solid.get(), QColor(0, 0, 0, 0), far, u);
    auto quads = [&](QRhiGraphicsPipeline* pipe, QRhiShaderResourceBindings* numbers, QRhiBuffer* b, size_t n) {
        if (!b) return;
        cb->setGraphicsPipeline(pipe);
        cb->setViewport(whole);
        cb->setShaderResources(numbers);
        const QRhiCommandBuffer::VertexInput in(b, 0);
        cb->setVertexInput(0, 1, &in);
        cb->draw(4, quint32(n));
    };
    if (d->scene) {
        quads(d->p_line.get(), d->b_line.get(), d->lines.get(), d->scene->lines.size());
        quads(d->p_ball.get(), d->b_ball.get(), d->balls.get(), d->scene->balls.size());
        quads(d->p_glow.get(), d->b_glow.get(), d->balls.get(), d->scene->balls.size());
    }
    cb->endPass();
    // 2. the layers; the first starts before everything (white: 1), from an empty picture
    cb->beginPass(d->to_layer[1].get(), QColor(255, 255, 255, 255), far);
    cb->endPass();
    cb->beginPass(d->to_sofar[1].get(), QColor(0, 0, 0, 0), far);
    cb->endPass();
    const int mesh = quick && d->n_tri[1] ? 1 : 0;
    if (!d->n_tri[mesh]) layers = 0;
    auto full = [&](QRhiGraphicsPipeline* pipe, QRhiShaderResourceBindings* b) {
        cb->setGraphicsPipeline(pipe);
        cb->setViewport(whole);
        cb->setShaderResources(b);
        cb->draw(3);
    };
    const int per_frame = stop ? kStopLayers : kFrameLayers;
    for (int i = 0; i < layers; i++) {
        if (i && i % per_frame == 0) {
            end();
            if (stop && *stop) throw vol::Cancelled();
            begin();
        }
        const int to = i % 2;
        cb->beginPass(d->to_layer[to].get(), QColor(0, 0, 0, 0), far);
        cb->setGraphicsPipeline(d->p_mesh.get());
        cb->setViewport(whole);
        cb->setShaderResources(d->b_mesh[to].get());
        const QRhiCommandBuffer::VertexInput in(d->corners[mesh].get(), 0);
        cb->setVertexInput(0, 1, &in, d->tri[mesh].get(), 0, QRhiCommandBuffer::IndexUInt32);
        cb->drawIndexed(d->n_tri[mesh]);
        cb->endPass();
        cb->beginPass(d->to_sofar[to].get(), QColor(0, 0, 0, 0), far);
        full(d->p_slab.get(), d->b_slab[to].get());
        cb->endPass();
    }
    // 3. the rest
    cb->beginPass(d->to_out.get(), QColor(0, 0, 0, 0), far);
    full(d->p_last.get(), d->b_last[layers % 2].get());
    QRhiResourceUpdateBatch* r = rhi->nextResourceUpdateBatch();
    QRhiReadbackResult rb;
    r->readBackTexture(QRhiReadbackDescription(d->out.get()), &rb);
    cb->endPass(r);
    end();
    const qsizetype bpl = rb.data.size() / height;
    if (bpl < qsizetype(width) * 4) throw std::runtime_error("the GPU's picture could not be read back");
    return QImage(reinterpret_cast<const uchar*>(rb.data.constData()), width, height, bpl, QImage::Format_RGBA8888_Premultiplied).copy();
}
#endif  // LAMINA_NO_RHI

}  // namespace lamina::app
