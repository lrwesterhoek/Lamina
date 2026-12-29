/* What the tree solver's GPU kernels (metal/treepm.metal) and their host share: one definition for both (the Makefile
   prepends this file to the kernel source). Plain C++ that is also valid MSL: four-byte scalars and arrays of them. */
#ifndef LAMINA_TREEPM_GPU_PARAMS_H
#define LAMINA_TREEPM_GPU_PARAMS_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Places are integers, the box 2^32 of them long: a difference of two is that to the nearest periodic image, exact.
struct GravParticle {
    uint32_t x[3];
    float m;
};
// The tree again, level after level (treepm_gpu_tree.cc settle): the children of a node lie next to each other.
struct GravNode {
    uint32_t c[3];        // centre of mass
    float m, b, h;        // mass, radius around c, the particles' largest h
    uint32_t first;       // its first child, or a leaf's first particle
    uint32_t count;       // how many; with kGravLeaf, a leaf's
};
struct GravQuad {
    float q[6];           // sum m d_i d_j about c: xx yy zz xy xz yz
};
struct GravTarget {
    uint32_t i;           // a particle that wants its force
    float a;              // the size of its last one
};
struct GravForce {
    float g[3];
};
struct GravCount {
    uint32_t pp, pc, opened, steps;   // a group's particles and nodes summed over, nodes looked at, steps of its walk
};

struct GravParams {
    float unit, per_unit;             // the box / 2^32 and its inverse
    float rcut, rc2;                  // the tree force's range and its square
    float tw, b3, b5x2, b7x4;         // t = r^2 tw - 1, b^3, 2 b^5, 4 b^7 (treepm.cc)
    float theta2, err;                // the opening angle's square; the error allowed over |g|, times m b^3 / d^5
    float g;                          // the gravitational constant
    float half_box;
    float h0[7], h1[6], h2[5];      // H(w) in powers of t, its derivatives
    uint32_t base;                    // the dispatch's first group, or its first node
};

#ifdef __METAL_VERSION__
#define LAMINA_GRAV_CONST constant
#else
#define LAMINA_GRAV_CONST constexpr
#endif
LAMINA_GRAV_CONST uint32_t kGravLeaf = 0x80000000u;
LAMINA_GRAV_CONST uint32_t kGravLanes = 32;      // threads of a group: Apple's SIMD width
LAMINA_GRAV_CONST uint32_t kGravNodeBits = 29;   // node numbers in the walk's stack, beside the number of siblings - 1

static_assert(sizeof(GravParticle) == 16 && sizeof(GravNode) == 32 && sizeof(GravQuad) == 24 && sizeof(GravTarget) == 8 &&
              sizeof(GravForce) == 12 && sizeof(GravCount) == 16 && sizeof(GravParams) == 31 * 4, "no padding: host == kernel");

#endif
