// The optional mean-field fields the app offers (lamina meanfield --extra, MEAN_FIELD_EXTRA; fieldset.h
// extra_options): the Grids and Pipeline tabs' ticks and the Runs tab's Write mean-field grids
// (tests/_reference_patches.py MEAN_FIELD_EXTRAS).
#pragma once

#include <cstddef>

#include "../field_table.h"

namespace lamina::app {

struct MeanFieldExtra {
    const char *option, *label, *tip;
};
inline constexpr MeanFieldExtra kMeanFieldExtras[] = {
    {"potential", "potential φ", "The peculiar gravitational potential of the density contrast, in (km/s)² (.a_phi, 1 cube)."},
    {"qcriterion", "Q-criterion", "(|Ω|² − |S|²)/2 of the mean-field velocity gradient: where rotation beats strain (.a_velQ, 1 cube)."},
    {"helicity", "helicity", "v·(∇×v) of the mean-field velocity (.a_velHelicity, 1 cube)."},
    {"helmholtz", "Helmholtz split", "The velocity's curl-free and rotational parts, which add up to it (.a_velCurlFree, .a_velRot, 6 cubes)."},
    {"tidal", "tidal tensor", "∂ᵢ∂ⱼ∇⁻²δ, its trace the density contrast (.a_tidal, 6 cubes)."},
    {"acceleration", "acceleration", "The peculiar acceleration −∇φ, in (km/s)²/Mpc (.a_accel, 3 cubes)."},
    {"velocity_linear", "linear velocity", "The linear-theory velocity −aHf∇∇⁻²δ, in km/s, to set beside the velocity (.a_velLin, 3 cubes)."},
    {"momentum", "momentum", "ρ/ρ̄ times the velocity (.a_momentum, 3 cubes). A grid run deposits it exactly (on the CPU); for a finished output it comes from the grids."},
    {"density_gradient", "density gradient", "∇δ, per Mpc (.a_denGrad, 3 cubes). A grid run deposits it exactly (on the CPU); for a finished output it comes from the grids."},
};

// the same options in the same order as the field table's (src/field_table.h: lamina meanfield --extra takes these)
constexpr bool extras_match_table() {
    if (sizeof(kMeanFieldExtras) / sizeof(kMeanFieldExtras[0]) !=
        sizeof(fieldtable::kExtraOptions) / sizeof(fieldtable::kExtraOptions[0]))
        return false;
    for (size_t i = 0; i < sizeof(kMeanFieldExtras) / sizeof(kMeanFieldExtras[0]); ++i)
        if (!fieldtable::same(kMeanFieldExtras[i].option, fieldtable::kExtraOptions[i])) return false;
    return true;
}
static_assert(extras_match_table(), "mean_field_extras.h: the options differ from src/field_table.h kExtraOptions");

// The face gradient's stream-average twins (PS_STREAM_TWINS, '--ps-stream-twins'): the Grids and Pipeline tabs' ticks
// (tests/_reference_patches.py STREAM_TWINS).
inline constexpr MeanFieldExtra kStreamTwins[] = {
    {"divergence", "divergence", "The stream average of each stream's own divergence (.a_velDivStreams, 1 cube)."},
    {"gradient", "gradient", "The stream average of each stream's own velocity gradient, where the gradient is written (.a_velGradStreams, 9 cubes)."},
    {"shear", "shear", "The stream average of each stream's own shear, where the shear is written (.a_velShearStreams, 5 cubes)."},
    {"vorticity", "vorticity", "The stream average of each stream's own vorticity, where the vorticity is written (.a_velVortStreams, 3 cubes)."},
};

// PS-DTFE's density-weighted velocity and its derivatives (PS_DENSITY_WEIGHTED, '--field velocityRho_a' ...; Hahn, Angulo &
// Abel 2015): the Grids and Pipeline tabs' ticks (tests/_reference_patches.py DENSITY_WEIGHTED). Luuk's choice of 17 Dec:
// optional ticks, none by default.
inline constexpr MeanFieldExtra kDensityWeighted[] = {
    {"velocity", "velocity", "The streams' velocities weighted by their density, Σρv/Σρ: the cell's momentum over its mass (.a_velRho, 3 cubes)."},
    {"divergence", "divergence", "The divergence of the density-weighted velocity, from the momentum and density through the cell faces (.a_velDivRho, 1 cube)."},
    {"shear", "shear", "The shear of the density-weighted velocity, from the momentum and density through the cell faces (.a_velShearRho, 5 cubes)."},
    {"vorticity", "vorticity", "The vorticity of the density-weighted velocity, from the momentum and density through the cell faces (.a_velVortRho, 3 cubes)."},
};

}  // namespace lamina::app
