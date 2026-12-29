// The signatures of the NEXUS+ method (Cautun, van de Weygaert & Jones 2013) over a periodic grid of n^3 cells: how much a
// cell looks like the inside of a node, a filament or a wall at one Gaussian smoothing scale, from the three eigenvalues of
// the smoothed field's second derivatives. The field is transformed once and its spectrum kept; a scale's smoothed
// derivatives are then made a plane of cells at a time, so that no smoothed grid is ever held, and one scale takes no more
// memory than ten.
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <vector>

#include "../base/batch_fft.h"
#include "../base/simd_lanes.h"

namespace lamina {

// A signature in 16 bits: its power of two (2^-32 to 2^32) and ten bits of the rest, so steps of a thousandth. 0: none, or
// below 2^-32. The order is kept: a signature is at least of(code) exactly where its own code is at least that code.
struct SignatureCode {
    static constexpr int32_t kBase = (127 - 32) << 10;
    static constexpr int kCodes = 1 << 16;
    static uint16_t code(float s) {
        const int32_t c = (std::bit_cast<int32_t>(s) >> 13) - kBase;
        return uint16_t(std::clamp(c, 0, kCodes - 1));
    }
    static float of(int code) { return code > 0 ? std::bit_cast<float>((code + kBase) << 13) : 0.f; }   // the smallest signature with it
};

class NexusScales {
public:
    explicit NexusScales(int n);
    // The bytes the object holds at its largest: the spectrum, and one scale's work on 'threads' threads.
    static double bytes(int64_t n, int threads);

    // Take the transform of a field, given a plane of n x n values at a time (x, any order, on many threads).
    void transform(const std::function<void(int64_t x, float* plane)>& field);

    // With s the smoothing length in cells, G_s the Gaussian exp(-k^2 s^2 / 2) and derivatives times s^2:
    // the field G_s * f itself; per cell the larger of what 'node' holds and the node signature
    void nodes(double s, uint16_t* node) const;
    // the field 10^(G_s * g), g the field transformed (a logarithm): its mean over the box
    double mean_power(double s) const;
    // the field c 10^(G_s * g): the larger of what 'filament' and 'wall' hold and the signatures
    void filaments_walls(double s, double c, uint16_t* filament, uint16_t* wall) const;

private:
    enum class Pass { Linear, Log, Mean };
    template <Pass P>
    double pass(double s, double c, uint16_t* a, uint16_t* b) const;

    int n_, half_, blocks_;      // cells a side; modes along z; batches of W of them
    size_t batch_, plane_;       // floats of n modes along y (or x) of one batch, and of all batches
    int sets_, planes_;          // the planes made together are 'sets_' apart: sets_ x planes_ = n
    BatchFft fft_, fft_set_;     // along a whole axis; along x, over the planes of a set
    // the spectrum, planes of x, in each the batches of z modes, in each the y modes: W real parts, W imaginary parts
    simd::Floats spectrum_;
};

}  // namespace lamina
