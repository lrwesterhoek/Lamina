// The boxes 'lamina twin' and 'lamina box-set' know by name.
#pragma once
#include <string>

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

inline const TwinPreset* twin_preset(const std::string& name) {
    for (const auto& p : kTwinPresets)
        if (name == p.name) return &p;
    return nullptr;
}

// a box set's density grid, cells per axis, for boxes of this many particles per axis
inline int set_grid(int particles) { return particles > 400 ? 1024 : particles > 200 ? 512 : 256; }

}  // namespace lamina
