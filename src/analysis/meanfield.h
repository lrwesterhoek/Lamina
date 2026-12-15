// The mean-field velocity derivatives in memory (lamina meanfield writes them to files).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lamina {

// The mean-field divergence of the (n, n, n, 3) velocity grid file 'vel_path' (float32 or float64 by 'bytes') of a
// periodic box of box_mpc: raw u-units per Mpc, as FieldSet.mean_field('divergence', scaled=False) gives it and
// 'lamina meanfield' writes it (FFTW in the grid's precision, numpy's wave numbers with the Nyquist mode zeroed). One
// velocity component at a time: two transform arrays of the grid's precision. The values widened to double.
std::vector<double> mean_field_divergence(const std::string& vel_path, int64_t n, double box_mpc, int bytes);

// The mean-field V-web of the same velocity grid, as FieldSet.mean_field('vweb') gives it (fields.mean_field_derivatives):
// the six components of g + g^T (g_ab = d v_a / d x_b, spectral, FFTW in the grid's precision), the eigenvalues of
// -sqrt(a) / (2 H0) times them (Cardano in double, fields.symmetric_eigenvalues3) and how many exceed lambda_th in the
// grid's precision: 0 void, 1 wall, 2 filament, 3 node, as float. a or h <= 0: 1, as the binary. Memory: the six
// components in the grid's precision and three transform arrays (two velocity spectra and the sum), checked against
// what is free (throws std::runtime_error).
std::vector<float> mean_field_vweb(const std::string& vel_path, int64_t n, double box_mpc, int bytes, double scale_factor,
                                   double hubble_h, double lambda_th);
// Its memory, in bytes.
double mean_field_vweb_bytes(int64_t n, int bytes);

// The mean-field components of 'name' ("divergence" or "shear": dtfelib.fields._velgrad_terms, the binary's order) of
// the same velocity grid, raw u-units per Mpc, one at a time: sink(c, cube) gets component c as n^3 values of the
// grid's precision (float* when bytes is 4, double* when 8), valid during the call. The three velocity spectra are
// kept while the components are made: about four transform arrays and one cube, checked against what is free.
void mean_field_components(const std::string& vel_path, int64_t n, double box_mpc, int bytes, const std::string& name,
                           const std::function<void(int, const void*)>& sink);

}  // namespace lamina
