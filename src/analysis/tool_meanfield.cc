// The mean-field velocity derivatives in memory (meanfield.h): what Explore computes for an output whose mean-field
// grids are not written. 'lamina meanfield' (tool_meanfield_write.cc) writes them as grids.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <fftw3.h>
#include "../posix_compat.h"
#include <omp.h>

#include "meanfield.h"
#include "meanfield_fft.h"
#include "cli.h"
#include "fieldset.h"
#include "spectral.h"
#include "tools.h"
#include "util.h"

namespace lamina {

using namespace mfdetail;

namespace {

template <class R>
std::vector<R> divergence_in_memory(const std::string& vel_path, size_t n, double box) {
    Padded<R> acc(n), comp(n);
    std::memset(acc.p, 0, acc.count * sizeof(R));
    const auto k_full = wavenumbers(int64_t(n), box, false), k_half = wavenumbers(int64_t(n), box, true);
    std::vector<R> ik_full(k_full.size()), ik_half(k_half.size());
    for (size_t i = 0; i < k_full.size(); i++) ik_full[i] = R(k_full[i]);
    for (size_t i = 0; i < k_half.size(); i++) ik_half[i] = R(k_half[i]);
    const size_t h = n / 2 + 1;
    auto r2c = FFT<R>::r2c(n, comp.p);
    for (int a = 0; a < 3; a++) {
        // component a, read in slabs into its padded array
        FILE* f = std::fopen(vel_path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot read " + vel_path);
        const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * 3 * sizeof(R)));
        std::vector<R> slab;
        for (size_t s = 0; s < n; s += step) {
            const size_t m = std::min(step, n - s);
            slab.resize(m * n * n * 3);
            if (std::fread(slab.data(), sizeof(R), slab.size(), f) != slab.size()) {
                std::fclose(f);
                throw std::runtime_error("cannot read " + vel_path + " (shorter than " + std::to_string(n) + "^3 x 3)");
            }
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(m); i++)
                for (size_t j = 0; j < n; j++)
                    for (size_t l = 0; l < n; l++) comp.real(s + size_t(i), j, l) = slab[((size_t(i) * n + j) * n + l) * 3 + size_t(a)];
        }
        std::fclose(f);
        FFT<R>::execute(r2c);
        // the term g_aa (coefficient 1): acc += spec_a * (i k_a), as write_grids forms it
        const R coef = R(1.0);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(n); i++)
            for (size_t j = 0; j < n; j++)
                for (size_t l = 0; l < h; l++) {
                    const R kb = a == 0 ? ik_full[size_t(i)] : a == 1 ? ik_full[j] : ik_half[l];
                    const R kc = kb * coef;
                    const size_t mm = (size_t(i) * n + j) * h + l;
                    const R sr = comp.p[2 * mm], si = comp.p[2 * mm + 1];
                    acc.p[2 * mm] += R(0) - si * kc;
                    acc.p[2 * mm + 1] += sr * kc;
                }
    }
    FFT<R>::destroy(r2c);
    auto c2r = FFT<R>::c2r(n, acc.p);
    FFT<R>::execute(c2r);
    FFT<R>::destroy(c2r);
    const R inv = R(1.0 / (double(n) * double(n) * double(n)));
    std::vector<R> out(n * n * n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++)
        for (size_t j = 0; j < n; j++)
            for (size_t l = 0; l < n; l++) out[(size_t(i) * n + j) * n + l] = R(acc.real(size_t(i), j, l) * inv);
    return out;
}

// Velocity component a of the (n, n, n, 3) grid file, read in slabs into the padded array 'comp'.
template <class R>
void read_component(const std::string& vel_path, size_t n, int a, Padded<R>& comp) {
    FILE* f = std::fopen(vel_path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + vel_path);
    const size_t step = std::max<size_t>(1, kSlabBytes / (n * n * 3 * sizeof(R)));
    std::vector<R> slab;
    for (size_t s = 0; s < n; s += step) {
        const size_t m = std::min(step, n - s);
        slab.resize(m * n * n * 3);
        if (std::fread(slab.data(), sizeof(R), slab.size(), f) != slab.size()) {
            std::fclose(f);
            throw std::runtime_error("cannot read " + vel_path + " (shorter than " + std::to_string(n) + "^3 x 3)");
        }
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < int64_t(m); i++)
            for (size_t j = 0; j < n; j++)
                for (size_t l = 0; l < n; l++)
                    comp.real(s + size_t(i), j, l) = slab[((size_t(i) * n + j) * n + l) * 3 + size_t(a)];
    }
    std::fclose(f);
}

// The spectrum of velocity component a in 'buf' (the in-place r2c transform).
template <class R>
void spectrum_of(const std::string& vel_path, size_t n, int a, Padded<R>& buf) {
    read_component(vel_path, n, a, buf);
    auto plan = FFT<R>::r2c(n, buf.p);
    FFT<R>::execute(plan);
    FFT<R>::destroy(plan);
}

// acc += spec * (i k_b coef), each product in R as numpy forms spec * (ik[b] * coef) in complex64 / complex128
template <class R>
void add_term(Padded<R>& acc, const Padded<R>& spec, const std::vector<R>& ik_full, const std::vector<R>& ik_half,
              int b, double coef) {
    const size_t n = acc.n, h = acc.h;
    const R c = R(coef);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++)
        for (size_t j = 0; j < n; j++)
            for (size_t l = 0; l < h; l++) {
                const R kb = b == 0 ? ik_full[size_t(i)] : b == 1 ? ik_full[j] : ik_half[l];
                const R kc = kb * c;
                const size_t mm = (size_t(i) * n + j) * h + l;
                const R sr = spec.p[2 * mm], si = spec.p[2 * mm + 1];
                acc.p[2 * mm] += R(0) - si * kc;
                acc.p[2 * mm + 1] += sr * kc;
            }
}

// The inverse transform of 'acc' (destroyed), normalised, into 'out' (n^3 in R)
template <class R>
void inverse_into(Padded<R>& acc, std::vector<R>& out) {
    const size_t n = acc.n;
    auto c2r = FFT<R>::c2r(n, acc.p);
    FFT<R>::execute(c2r);
    FFT<R>::destroy(c2r);
    const R inv = R(1.0 / (double(n) * double(n) * double(n)));
    out.resize(n * n * n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); i++)
        for (size_t j = 0; j < n; j++)
            for (size_t l = 0; l < n; l++) out[(size_t(i) * n + j) * n + l] = R(acc.real(size_t(i), j, l) * inv);
}


template <class R>
void components_in_memory(const std::string& vel_path, size_t n, double box, const std::string& name,
                          const std::function<void(int, const void*)>& sink) {
    const auto k_full = wavenumbers(int64_t(n), box, false), k_half = wavenumbers(int64_t(n), box, true);
    std::vector<R> ik_full(k_full.size()), ik_half(k_half.size());
    for (size_t i = 0; i < k_full.size(); i++) ik_full[i] = R(k_full[i]);
    for (size_t i = 0; i < k_half.size(); i++) ik_half[i] = R(k_half[i]);
    std::unique_ptr<Padded<R>> spec[3];
    Padded<R> acc(n);
    std::vector<R> out;
    const auto terms = velgrad_terms(name);
    for (size_t c = 0; c < terms.size(); c++) {
        std::memset(acc.p, 0, acc.count * sizeof(R));
        for (const Term& t : terms[c]) {
            if (!spec[t.a]) {
                spec[t.a] = std::make_unique<Padded<R>>(n);
                spectrum_of(vel_path, n, t.a, *spec[t.a]);
            }
            add_term(acc, *spec[t.a], ik_full, ik_half, t.b, t.coef);
        }
        inverse_into(acc, out);
        sink(int(c), out.data());
    }
}

}  // namespace

void mean_field_components(const std::string& vel_path, int64_t n, double box_mpc, int bytes, const std::string& name,
                           const std::function<void(int, const void*)>& sink) {
    const double cube = double(n) * double(n) * double(n);
    const double need = 4.0 * double(n) * double(n) * double(n / 2 + 1) * 2.0 * double(bytes) + cube * double(bytes) +
                        double(kSlabBytes);
    const double avail = available_memory_bytes();
    if (avail > 0 && need > avail) {
        char b[256];
        std::snprintf(b, sizeof b, "the mean-field %s of a %lld^3 grid needs about %.1f GB of memory and %.1f GB is "
                      "available", name.c_str(), static_cast<long long>(n), need / 1e9, avail / 1e9);
        throw std::runtime_error(b);
    }
    if (bytes == 8) return components_in_memory<double>(vel_path, size_t(n), box_mpc, name, sink);
    components_in_memory<float>(vel_path, size_t(n), box_mpc, name, sink);
}

std::vector<double> mean_field_divergence(const std::string& vel_path, int64_t n, double box_mpc, int bytes) {
    if (bytes == 8) return divergence_in_memory<double>(vel_path, size_t(n), box_mpc);
    const std::vector<float> f = divergence_in_memory<float>(vel_path, size_t(n), box_mpc);
    return std::vector<double>(f.begin(), f.end());
}

std::vector<float> mean_field_divergence_f32(const std::string& vel_path, int64_t n, double box_mpc) {
    return divergence_in_memory<float>(vel_path, size_t(n), box_mpc);
}

}  // namespace lamina
