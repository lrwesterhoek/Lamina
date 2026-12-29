// Numbers of astronomy that several files need the same, under the name of what they are.
#pragma once

namespace lamina {

// IllustrisTNG's cosmology (Planck 2015, arXiv:1502.01589, flat): a file that names no other is taken to be of it, and
// lamina twin's runs have it unless told otherwise
inline constexpr double kTngH = 0.6774, kTngOmegaM = 0.3089, kTngOmegaL = 0.6911, kTngOmegaB = 0.0486, kTngSigma8 = 0.8159, kTngNs = 0.9667;

inline constexpr double kRhoCrit = 2.77536627e11;      // the critical density today, h^2 Msun / Mpc^3
inline constexpr double kRhoCrit10 = 27.7536627;       // ... in 1e10 Msun/h and Mpc/h
inline constexpr double kGyrPerMpcKms = 977.792221;    // Mpc / (km/s) in Gyr

// The linear contrast at which a sphere has collapsed (delta_c), as the formulas it goes into round it
inline constexpr double kDeltaC = 1.686;               // the void size functions' void-in-cloud barrier
inline constexpr double kDeltaCollapse = 1.68647;      // Colossus's peak height nu = delta_c / sigma

}  // namespace lamina
