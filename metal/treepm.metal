//  The tree solver's short-range gravity on the GPU (src/analysis/sim/treepm.cc has the method and the same sums for the
//  CPU). treeMoments: a level of the tree, its nodes' mass, centre, radius and quadrupole from their particles or
//  children. treeForces: one SIMD-group of 32 threads for up to 32 neighbouring particles. The threads walk the tree
//  together, each looking at a node of its own; the nodes and particles found wait until there are 32 of a kind. Then
//  each thread takes one, and they go round the SIMD-group, so that every particle meets every source: nothing is
//  written but the forces.
//  Plain enough to compile as C++ too: tests/treepm_gpu_emulated.cc runs it on the CPU through tests/metal_shim, 32
//  threads in lockstep.
#include <metal_stdlib>
using namespace metal;

static inline float3 awayFrom(device const uint32_t* x, uint3 c, float unit) {
    return float3(as_type<int3>(uint3(x[0], x[1], x[2]) - c)) * unit;
}

// ---------------------------------------------------------------- the nodes

kernel void treeMoments(device const GravParticle* src  [[buffer(0)]],
                        device const float*        soft [[buffer(1)]],
                        device GravNode*           node [[buffer(2)]],
                        device GravQuad*           quad [[buffer(3)]],
                        constant GravParams&       P    [[buffer(7)]],
                        uint                       id   [[thread_position_in_grid]])
{
    uint const n = P.base + id, first = node[n].first, word = node[n].count, count = word & ~kGravLeaf;
    bool const leaf = (word & kGravLeaf) != 0u;
    // about the first particle's or child's place (to the nearest image: in a node over half the box across, which
    // is too large for its distance to be used, that may be another one than its neighbours')
    uint3 const o = leaf ? uint3(src[first].x[0], src[first].x[1], src[first].x[2])
                         : uint3(node[first].c[0], node[first].c[1], node[first].c[2]);
    float m = 0.0f, h = 0.0f;
    float3 c = float3(0.0f);
    for (uint k = 0; k < count; ++k) {
        float const mk = leaf ? src[first + k].m : node[first + k].m;
        c += mk * (leaf ? awayFrom(src[first + k].x, o, P.unit) : awayFrom(node[first + k].c, o, P.unit));
        m += mk;
        h = max(h, leaf ? soft[first + k] : node[first + k].h);
    }
    c /= m;
    uint3 const at = o + as_type<uint3>(int3(rint(c * P.per_unit)));
    float r = 0.0f;
    float3 s = float3(0.0f), t = float3(0.0f);   // xx yy zz, xy xz yz
    for (uint k = 0; k < count; ++k) {
        float const mk = leaf ? src[first + k].m : node[first + k].m;
        float3 const d = leaf ? awayFrom(src[first + k].x, at, P.unit) : awayFrom(node[first + k].c, at, P.unit);
        s += mk * d * d;
        t += mk * float3(d.x * d.y, d.x * d.z, d.y * d.z);
        if (leaf) {
            r = max(r, dot(d, d));
        } else {
            device const float* q = quad[first + k].q;
            s += float3(q[0], q[1], q[2]);
            t += float3(q[3], q[4], q[5]);
            r = max(r, sqrt(dot(d, d)) + node[first + k].b);
        }
    }
    node[n].c[0] = at.x, node[n].c[1] = at.y, node[n].c[2] = at.z;
    node[n].m = m;
    node[n].b = (leaf ? sqrt(r) : r) * (1.0f + 1e-6f) + 2.0f * P.unit;
    node[n].h = h;
    quad[n].q[0] = s.x, quad[n].q[1] = s.y, quad[n].q[2] = s.z;
    quad[n].q[3] = t.x, quad[n].q[4] = t.y, quad[n].q[5] = t.z;
}

// ---------------------------------------------------------------- the forces

static inline float powers0(constant GravParams& P, float t) {
    float v = P.h0[6];
    v = v * t + P.h0[5], v = v * t + P.h0[4], v = v * t + P.h0[3], v = v * t + P.h0[2], v = v * t + P.h0[1], v = v * t + P.h0[0];
    return v;
}
static inline float powers1(constant GravParams& P, float t) {
    float v = P.h1[5];
    v = v * t + P.h1[4], v = v * t + P.h1[3], v = v * t + P.h1[2], v = v * t + P.h1[1], v = v * t + P.h1[0];
    return v;
}
static inline float powers2(constant GravParams& P, float t) {
    float v = P.h2[4];
    v = v * t + P.h2[3], v = v * t + P.h2[2], v = v * t + P.h2[1], v = v * t + P.h2[0];
    return v;
}

// a particle's force outside all softening lengths (treepm.cc sum_far)
static inline float3 farForce(constant GravParams& P, float4 s, float3 me) {
    float3 const d = s.xyz - me;
    float const r2 = dot(d, d), ri = rsqrt(r2);
    float const f = r2 < P.rc2 ? s.w * (ri * ri * ri - P.b3 * powers0(P, r2 * P.tw - 1.0f)) : 0.0f;
    return f * d;
}

// ... and with Gadget's spline (sum_near)
static inline float3 nearForce(constant GravParams& P, float4 s, float h, float3 me) {
    float3 const d = s.xyz - me;
    float const r2 = dot(d, d), hi = 1.0f / h, h3 = hi * hi * hi;
    float const u = sqrt(r2) * hi, u2 = u * u, us = max(u, 0.25f), ui = 1.0f / us, ui3 = ui * ui * ui;
    float const inner = 10.666666667f + u2 * (32.0f * u - 38.4f);
    float const outer = 21.333333333f - 48.0f * us + 38.4f * us * us - 10.666666667f * us * us * us - 0.066666667f * ui3;
    float const r3 = h3 * (u < 0.5f ? inner : u < 1.0f ? outer : ui3);
    float const f = r2 < P.rc2 ? s.w * (r3 - P.b3 * powers0(P, r2 * P.tw - 1.0f)) : 0.0f;
    return f * d;
}

// a node's: monopole and quadrupole (sum_cells); half the trace of the quadrupole beside it
static inline float3 cellForce(constant GravParams& P, float4 s, float3 q, float3 w, float half_trace, float3 me) {
    float3 const d = s.xyz - me;
    float const r2 = dot(d, d), t = r2 * P.tw - 1.0f;
    float const ri = rsqrt(r2), ri2 = ri * ri, r3 = ri * ri2, r5 = r3 * ri2, r7 = r5 * ri2;
    float const d1 = P.b3 * powers0(P, t) - r3;
    float const d2 = 3.0f * r5 + P.b5x2 * powers1(P, t);
    float const d3 = P.b7x4 * powers2(P, t) - 15.0f * r7;
    float3 const v = float3(q.x * d.x + w.x * d.y + w.y * d.z, w.x * d.x + q.y * d.y + w.z * d.z, w.y * d.x + w.z * d.y + q.z * d.z);
    float const f = s.w * d1 + half_trace * d2 + 0.5f * dot(v, d) * d3;
    return r2 < P.rc2 ? -(f * d + d2 * v) : float3(0.0f);
}

// The threads for which something holds, as bits. A ballot costs a seventh of a sum over the SIMD-group, but before
// macOS 27 (Metal 4.1) Apple's compiler had an error in it (FB20113490, by the notes of Mesa's Metal driver).
static inline uint threadsWith(bool yes, uint bit) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ < 410
    return simd_or(yes ? bit : 0u);
#else
    (void)bit;
    return uint(simd_vote::vote_t(simd_ballot(yes)));
#endif
}

// The walk's stack holds blocks of siblings. A step takes four of them, or one when many wait: a block's descendants
// then add at most 7 blocks a level, and the tree has at most 22 levels.
constant uint kStack = 384, kMany = 384 - 28 - 7 * 22;

enum Verdict : uint { kSkip = 0, kOpen = 1, kCell = 2, kFar = 3, kNear = 4 };

kernel void treeForces(device const GravParticle* src    [[buffer(0)]],
                       device const float*        soft   [[buffer(1)]],
                       device const GravNode*     node   [[buffer(2)]],
                       device const GravQuad*     quad   [[buffer(3)]],
                       device const GravTarget*   target [[buffer(4)]],
                       device const uint32_t*     group  [[buffer(5)]],   // a group's first target; one more at the end
                       device GravForce*          force  [[buffer(6)]],
                       constant GravParams&       P      [[buffer(7)]],
                       device GravCount*          counts [[buffer(8)]],
                       uint                       gid    [[threadgroup_position_in_grid]],
                       uint                       lane   [[thread_index_in_simdgroup]])
{
    threadgroup uint32_t stack[kStack], cells[64], leaves[32];
    uint const g = P.base + gid, first = group[g], mine = first + min(lane, group[g + 1] - first - 1u);
    uint const bit = 1u << lane, below = bit - 1u;   // this thread, those before it

    // the group: its middle, half its size on each axis, the smallest force and the largest softening in it
    uint const i = target[mine].i;
    uint3 const x = uint3(src[i].x[0], src[i].x[1], src[i].x[2]), x0 = simd_shuffle(x, ushort(0));
    float3 const from = float3(as_type<int3>(x - x0)) * P.unit;
    float3 const middle = 0.5f * (simd_min(from) + simd_max(from));
    uint3 const c = x0 + as_type<uint3>(int3(rint(middle * P.per_unit)));
    float3 me = float3(as_type<int3>(x - c)) * P.unit;
    float3 const half_size = simd_max(fabs(me));
    float const err = P.err * simd_min(target[mine].a), hi = soft[i], hmax = simd_max(hi);
    float const widest = P.half_box - P.rcut - max(half_size.x, max(half_size.y, half_size.z));   // (a node has one nearest image)
    float4 const nothing = float4(half_size + float3(P.rcut), 0.0f);   // a source out of every particle's reach

    float3 acc = float3(0.0f);
    uint pp = 0u, pc = 0u, opened = 0u, steps = 0u;
    uint n_cells = 0u;                               // that wait in cells[], less than 32 between the steps
    uint n_far = 0u, n_near = 0u, far = 0u, near = 0u;   // particles that wait, one a thread in the first n_ threads
    if (lane == 0u) stack[0] = 0u;   // the root
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint waiting = 1u;
    while (waiting > 0u) {
        // ---- each thread a node: eight threads for a block
        uint const take = waiting > kMany ? 1u : min(waiting, 4u), block = lane >> 3, child = lane & 7u;
        uint const word = block < take ? stack[waiting - 1u - block] : 0u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        waiting -= take;
        uint verdict = kSkip, at = 0u, count = 0u;
        bool const looks = block < take && child <= (word >> kGravNodeBits);
        if (looks) {
            uint const n = (word & ((1u << kGravNodeBits) - 1u)) + child;
            GravNode const o = node[n];
            float3 const d = float3(as_type<int3>(uint3(o.c[0], o.c[1], o.c[2]) - c)) * P.unit;
            float3 const e = max(fabs(d) - half_size, float3(0.0f));
            float const d2 = dot(e, e), reach = P.rcut + o.b, b2 = o.b * o.b;
            bool const wide = o.b > widest, leaf = (o.count & kGravLeaf) != 0u;
            count = o.count & ~kGravLeaf;
            if (wide || d2 <= reach * reach) {
                float const d1 = sqrt(d2);
                bool const touch = wide || d1 - o.b <= max(o.h, hmax);
                bool const small = err > 0.0f ? o.m * b2 * o.b < err * d2 * d2 * d1 : b2 < 0.16f * d2;
                if (!touch && small && b2 < P.theta2 * d2 && !(leaf && count <= 3u)) {
                    verdict = kCell;
                    at = n;
                } else if (leaf) {
                    verdict = touch ? kNear : kFar;
                    at = o.first;
                } else {
                    verdict = kOpen;
                    at = o.first | (count - 1u) << kGravNodeBits;
                }
            }
        }
        uint const open = threadsWith(verdict == kOpen, bit), good = threadsWith(verdict == kCell, bit);
        if (verdict == kOpen) stack[waiting + popcount(open & below)] = at;
        if (verdict == kCell) cells[n_cells + popcount(good & below)] = at;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        waiting += popcount(open);
        n_cells += popcount(good);
        pc += popcount(good);
        opened += popcount(threadsWith(looks, bit));
        ++steps;

        // The sums. What goes round are the particles with their forces where a source is a node, the sources where it is
        // a particle: the less to pass on. (Always one thread further: an M1 does that in two cycles, but takes 28 for a
        // value from a thread it knows only at run time, github.com/philipturner/metal-benchmarks, and three times as
        // long for a force made that way.)
        // ---- the nodes that will do
        while (n_cells >= 32u || (waiting == 0u && n_cells > 0u)) {
            uint const now = min(n_cells, 32u);
            n_cells -= now;
            float4 s = nothing;
            float3 q = float3(0.0f), w = float3(0.0f);
            if (lane < now) {
                uint const n = cells[n_cells + lane];
                s = float4(awayFrom(node[n].c, c, P.unit), node[n].m);
                q = float3(quad[n].q[0], quad[n].q[1], quad[n].q[2]);
                w = float3(quad[n].q[3], quad[n].q[4], quad[n].q[5]);
            }
            float const half_trace = 0.5f * (q.x + q.y + q.z);
            for (uint k = 0u; k < 32u; ++k) {
                acc += cellForce(P, s, q, w, half_trace, me);
                acc = simd_shuffle_rotate_down(acc, ushort(1));
                me = simd_shuffle_rotate_down(me, ushort(1));
            }
        }
        // ---- the leaves' particles: those that wait and the new leaves' in a row, 32 at a time
        for (uint kind = kFar; kind <= kNear; ++kind) {
            uint const with = threadsWith(verdict == kind, bit);
            uint waits = kind == kFar ? n_far : n_near, held = kind == kFar ? far : near;
            if (with == 0u && (waiting > 0u || waits == 0u)) continue;
            uint const many = verdict == kind ? count : 0u;
            uint const start = waits + simd_prefix_exclusive_sum(many), end = waits + simd_sum(many);
            if (verdict == kind) leaves[popcount(with & below)] = at - start;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            pp += end - waits;
            for (uint base = 0u;; base += 32u) {
                uint const place = base + lane;
                uint const before = popcount(threadsWith(verdict == kind && start < base, bit));
                uint const starts = simd_or(verdict == kind && start >= base && start < base + 32u ? 1u << (start - base) : 0u);
                bool const has = place < end;
                if (has && place >= waits) held = leaves[before + popcount(starts & ((2u << lane) - 1u)) - 1u] + place;
                if (end < base + 32u && (waiting > 0u || end <= base)) {   // too few: they wait
                    waits = max(end, base) - base;
                    break;
                }
                float4 s = has ? float4(awayFrom(src[held].x, c, P.unit), src[held].m) : nothing;
                if (kind == kFar) {
                    for (uint k = 0u; k < 32u; ++k) {
                        acc += farForce(P, s, me);
                        s = simd_shuffle_rotate_down(s, ushort(1));
                    }
                } else {
                    float h = has ? soft[held] : hi;
                    for (uint k = 0u; k < 32u; ++k) {
                        acc += nearForce(P, s, max(h, hi), me);
                        s = simd_shuffle_rotate_down(s, ushort(1));
                        h = simd_shuffle_rotate_down(h, ushort(1));
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (kind == kFar) n_far = waits, far = held;
            else n_near = waits, near = held;
        }
    }
    if (first + lane == mine) {
        force[mine].g[0] = P.g * acc.x, force[mine].g[1] = P.g * acc.y, force[mine].g[2] = P.g * acc.z;
    }
    if (lane == 0u) counts[g] = GravCount{pp, pc, opened, steps};
}
