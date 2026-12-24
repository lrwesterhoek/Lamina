// The mean-field velocity derivatives in memory (meanfield.h): what Explore computes for an output whose mean-field
// grids are not written. 'lamina meanfield' (tool_meanfield_write.cc) writes them as grids.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "meanfield.h"
#include "gradient_lines.h"
#include "grid_file.h"
#include "util.h"

namespace lamina {

using namespace mfdetail;

namespace {

bool stopped(const std::atomic<bool>* cancel) { return cancel && cancel->load(std::memory_order_relaxed); }

// The (n, n, n, 3) velocity grid file, whole unless 'cancel' was set meanwhile
template <class R>
AlignedArray<R> read_velocity(const std::string& path, size_t n, const std::atomic<bool>* cancel = nullptr) {
    const size_t layer = n * n * 3 * sizeof(R), piece = cancel ? size_t(1) << 22 : layer;
    AlignedArray<R> v(n * n * n * 3);
    char* const to = reinterpret_cast<char*>(v.data());
    const GridFile f(path, false);
    ForEach each;
#pragma omp parallel
    each.run(int64_t(n), [&](int64_t i) {
        const size_t begin = size_t(i) * layer, end = begin + layer;
        for (size_t at = begin; at < end && !stopped(cancel); at += piece) f.read(to + at, std::min(piece, end - at), at);
    });
    each.check();
    return v;
}

template <class R>
std::vector<R> divergence_in_memory(const std::string& vel_path, size_t n, double box) {
    AlignedArray<R> v = read_velocity<R>(vel_path, n);
    std::vector<R> out(n * n * n);
    GradientLines<R>(int64_t(n), box).component(v.data(), velgrad_terms("divergence").at(0), out.data());
    return out;
}

template <class R>
void components_in_memory(const std::string& vel_path, size_t n, double box, const std::string& name,
                          const std::function<void(int, const void*)>& sink, const std::atomic<bool>* cancel) {
    AlignedArray<R> v = read_velocity<R>(vel_path, n, cancel);
    const GradientLines<R> lines(int64_t(n), box);
    AlignedArray<R> out(n * n * n);
    const auto terms = velgrad_terms(name);
    for (size_t c = 0; c < terms.size(); c++) {
        if (!stopped(cancel)) lines.component(v.data(), terms[c], out.data(), cancel);
        if (stopped(cancel)) return;
        sink(int(c), out.data());
    }
}

}  // namespace

void mean_field_components(const std::string& vel_path, int64_t n, double box_mpc, int bytes, const std::string& name,
                           const std::function<void(int, const void*)>& sink, const std::atomic<bool>* cancel) {
    const double cube = double(n) * double(n) * double(n);
    const double need = 4.0 * cube * double(bytes) + double(kSlabBytes);
    const double avail = available_memory_bytes();
    if (avail > 0 && need > avail) {
        char b[256];
        std::snprintf(b, sizeof b, "the mean-field %s of a %lld^3 grid needs about %.1f GB of memory and %.1f GB is "
                      "available", name.c_str(), static_cast<long long>(n), need / gb::kMemory, avail / gb::kMemory);
        throw std::runtime_error(b);
    }
    if (bytes == 8) return components_in_memory<double>(vel_path, size_t(n), box_mpc, name, sink, cancel);
    components_in_memory<float>(vel_path, size_t(n), box_mpc, name, sink, cancel);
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
