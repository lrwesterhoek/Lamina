// The mean-field velocity derivatives in memory (lamina meanfield writes them to files).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lamina {

// The mean-field divergence of the (n, n, n, 3) velocity grid file 'vel_path' (float32 or float64 by 'bytes') of a
// periodic box of box_mpc: raw u-units per Mpc, as FieldSet.mean_field('divergence', scaled=False) gives it and
// 'lamina meanfield' writes it, to rounding (numpy's wave numbers with the Nyquist mode zeroed). It holds the velocity
// grid beside the result. The values widened to double.
std::vector<double> mean_field_divergence(const std::string& vel_path, int64_t n, double box_mpc, int bytes);
// The same of a float32 velocity grid, kept in float32 (the values above, half the memory).
std::vector<float> mean_field_divergence_f32(const std::string& vel_path, int64_t n, double box_mpc);

// The mean-field components of 'name' ("divergence", "shear", "vorticity" or "gradient": dtfelib.fields._velgrad_terms, the binary's order) of
// the same velocity grid, raw u-units per Mpc, one at a time: sink(c, cube) gets component c as n^3 values of the
// grid's precision (float* when bytes is 4, double* when 8), valid during the call: 'lamina meanfield's to rounding. The
// velocity grid is kept while the components are made: four cubes, checked against what is free. Once 'cancel' is set it
// returns soon, also from the middle of the read or of a component, without another sink.
void mean_field_components(const std::string& vel_path, int64_t n, double box_mpc, int bytes, const std::string& name,
                           const std::function<void(int, const void*)>& sink, const std::atomic<bool>* cancel = nullptr);

}  // namespace lamina
