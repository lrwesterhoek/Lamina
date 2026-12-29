// The boxes 'lamina twin' and 'lamina box-set' know by name, and their cosmology.
#pragma once
#include <cmath>
#include <string>

#include "../base/constants.h"
#include "../base/expansion.h"

namespace lamina {

struct TwinPreset {
    const char* name;
    double box;        // Mpc/h
    long seed;         // GenIC seed (TNG forum, topic 695)
    int particles;     // the -3 run's count, rounded to even
};
// Gpc: a box of TNG-Cluster's size (1003.8 Mpc) with a seed of its own, not TNG-Cluster's structures. 624^3 particles
// weigh 1.1e11 Msun/h; 910^3 (3.6e10 Msun/h) is what a 64 GB machine holds with --code pm.
inline constexpr TwinPreset kTwinPresets[] = {{"TNG300", 205.0, 2695896, 624}, {"TNG100", 75.0, 5463, 456},
                                              {"TNG50", 35.0, 8458657, 540}, {"Gpc", 680.0, 680910, 624}};

// the twins' cosmology unless told otherwise, TNG's, and the redshift that they start at
inline constexpr double kTwinOmegaM = kTngOmegaM, kTwinSigma8 = kTngSigma8, kTwinStart = 127.;

// The start of a twin with another matter density or sigma_8: where its matter has grown as far as the usual twin's has at
// z = 127. From z = 127 whatever the cosmology, the particles would be moved more or less at the start and in the first
// steps, and the multi-stream volume at z = 0 comes out up to 1.2% off, a third of what a run without dark energy differs by.
inline double twin_start(double omega_m, double sigma_8) {
    if (omega_m == kTwinOmegaM && sigma_8 == kTwinSigma8) return kTwinStart;
    const auto grown = [](double a, double om) { return growth_d(a, om, 1. - om); };
    const double d = grown(1. / (1. + kTwinStart), kTwinOmegaM) / grown(1., kTwinOmegaM) * kTwinSigma8 / sigma_8 * grown(1., omega_m);
    return std::round(1e3 * (1. / lambda_a_of_growth(d, omega_m) - 1.)) / 1e3;   // (six digits: as the settings files hold it)
}

inline const TwinPreset* twin_preset(const std::string& name) {
    for (const auto& p : kTwinPresets)
        if (name == p.name) return &p;
    return nullptr;
}

// a box set's density grid, cells per axis, for boxes of this many particles per axis
inline int set_grid(int particles) { return particles > 400 ? 1024 : particles > 200 ? 512 : 256; }

}  // namespace lamina
