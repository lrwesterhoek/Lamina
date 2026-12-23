// The TreePM force (treepm.h): octree, short-range sums and the mesh. The run itself is in treepm_run.cc.
//
// The potential of a point mass, 1/r, is split into erf(r / 2 r_s) / r, which the mesh sees, and erfc(r / 2 r_s) / r. With
// w = (r / 2 r_s)^2 the mesh's part of the force on a unit mass is -x H(w) / (2 r_s)^3,
//   H(w) = [erf(u) - 2 u exp(-u^2) / sqrt(pi)] / u^3,  u = sqrt(w),
// which is an entire function of w: one polynomial, no erfc, no division by u. The tree's part is Newton's (softened)
// minus that, and the quadrupole terms need H' and H'' only: with g(r) = 1/r - erf(r / 2 r_s)/r and D_{n+1} = D_n' / r,
//   D1 = -1/r^3 + b^3 H,  D2 = 3/r^5 + 2 b^5 H',  D3 = -15/r^7 + 4 b^7 H'',  b = 1 / (2 r_s)
//   force = M x D1 + tr(Q) x D2 / 2 + (Q x) D2 + (x Q x) x D3 / 2     (Q_ij = sum m d_i d_j about the centre of mass)
#include "treepm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>

#include <fftw3.h>
#include <omp.h>

#include "treepm_gpu_tree.h"
#include "treepm_tree.h"

namespace lamina {

using namespace treepm;

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr int kDeg = 10;              // the polynomial for H on [0, w_max]: to 6e-7 of Newton's force at a range of 5 r_s
// ... and a GPU's, for H and its two derivatives (a node's quadrupole, a small part of its force): to 2e-4, 1e-3 and 4e-3 of
// Newton's, a tenth of the opening's error
constexpr int kGpuDeg[3] = {6, 5, 4};
constexpr int64_t kShare = 8192;      // particles a thread moves at a time: a Mac's cores run at two speeds
constexpr size_t kFew = 16;           // particles that share the leaves within their reach

double h_exact(double w) {
    if (w < 0.05) {   // sum (-1)^n w^n / n! 4 / (sqrt(pi) (2 n + 3))
        double t = 1., s = 0.;
        for (int n = 0; n < 12; ++n) {
            s += t / (2. * n + 3.);
            t *= -w / (n + 1.);
        }
        return 4. / std::sqrt(M_PI) * s;
    }
    const double u = std::sqrt(w);
    return (std::erf(u) - 2. / std::sqrt(M_PI) * u * std::exp(-w)) / (w * u);
}

// f on [0, w_max] as a polynomial in t = 2 w / w_max - 1: its Chebyshev series, in powers of t
std::vector<double> fit(double w_max, double (*f)(double)) {
    const int n = kDeg + 1, m = 64;
    std::vector<double> c(n, 0.);
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < m; ++j) {
            const double th = M_PI * (j + 0.5) / m;
            c[k] += f(0.5 * w_max * (std::cos(th) + 1.)) * std::cos(k * th);
        }
        c[k] *= (k ? 2. : 1.) / m;
    }
    std::vector<double> out(n, 0.), a(n, 0.), b(n, 0.);   // T_{k-1}, T_k in powers
    a[0] = 1.;
    b[1] = 1.;
    out[0] += c[0];
    out[1] += c[1];
    for (int k = 2; k < n; ++k) {
        std::vector<double> t(n, 0.);
        for (int i = 0; i < n; ++i) t[i] = (i ? 2. * b[i - 1] : 0.) - a[i];
        for (int i = 0; i < n; ++i) out[i] += c[k] * t[i];
        a = b;
        b = t;
    }
    return out;
}

// The 'order'-th derivative of H on [0, w_max] as a polynomial of degree 'deg' in t = 2 w / w_max - 1, in powers of t: the
// one with the least squares of its error in shares of Newton's force (or of its derivative of that order, for a node's
// quadrupole), which is H's times w^(3/2 + order).
std::vector<double> short_fit(double w_max, int order, int deg) {
    constexpr int fine = 24, points = 64;
    const auto node = [](int j) { return M_PI * (j + 0.5) / points; };   // t = cos of it
    std::vector<double> c(fine + 3, 0.);   // H's Chebyshev series, then its derivative's
    for (int k = 0; k <= fine; ++k)
        for (int j = 0; j < points; ++j) c[size_t(k)] += h_exact(0.5 * w_max * (std::cos(node(j)) + 1.)) * std::cos(k * node(j)) * (k ? 2. : 1.) / points;
    for (int o = 0; o < order; ++o) {
        std::vector<double> d(fine + 3, 0.);
        for (int k = fine; k > 0; --k) d[size_t(k) - 1] = d[size_t(k) + 1] + 2. * k * c[size_t(k)];
        d[0] *= 0.5;
        for (double& v : d) v *= 2. / w_max;
        c = d;
    }
    // the normal equations for its coefficients in Chebyshev polynomials, by elimination
    const size_t n = size_t(deg) + 1;
    std::vector<double> a(n * (n + 1), 0.);
    for (int j = 0; j < points; ++j) {
        const double weight = std::pow(0.5 * (std::cos(node(j)) + 1.), 3 + 2 * order);
        double f = 0.;
        for (int k = 0; k <= fine; ++k) f += c[size_t(k)] * std::cos(k * node(j));
        for (size_t p = 0; p < n; ++p)
            for (size_t q = 0; q <= n; ++q) a[p * (n + 1) + q] += weight * std::cos(double(p) * node(j)) * (q < n ? std::cos(double(q) * node(j)) : f);
    }
    for (size_t p = 0; p < n; ++p)
        for (size_t r = 0; r < n; ++r) {
            const double by = a[r * (n + 1) + p] / a[p * (n + 1) + p];
            for (size_t q = p; r != p && q <= n; ++q) a[r * (n + 1) + q] -= by * a[p * (n + 1) + q];
        }
    std::vector<double> out(n, 0.), before(n, 0.), now(n, 0.);   // T_{k-1}, T_k in powers
    now[0] = 1.;
    for (size_t k = 0; k < n; ++k) {
        for (size_t i = 0; i < n; ++i) out[i] += a[k * (n + 1) + n] / a[k * (n + 1) + k] * now[i];
        std::vector<double> next(n, 0.);
        for (size_t i = 0; i < n; ++i) next[i] = (i ? (k ? 2. : 1.) * now[i - 1] : 0.) - before[i];
        before = now, now = next;
    }
    return out;
}

template <class T>
void permute(std::vector<T>& v, const std::vector<uint32_t>& idx, int width) {
    std::vector<T> out(v.size());
    const int64_t n = int64_t(idx.size());
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i)
        for (int d = 0; d < width; ++d) out[size_t(i) * width + d] = v[size_t(idx[size_t(i)]) * width + d];
    v.swap(out);
}

inline double wrap_near(double d, double box) { return d - box * std::nearbyint(d / box); }

}  // namespace

void treepm::radix_sort(uint64_t* key, uint32_t* idx, uint64_t* key2, uint32_t* idx2, size_t n, int bits, int threads) {
    constexpr int kBits = 11, kB = 1 << kBits;
    std::vector<size_t> hist(size_t(threads) * kB);
    uint64_t* const key_out = key;
    uint32_t* const idx_out = idx;
    for (int shift = 0; shift < bits; shift += kBits) {
        const uint64_t mask = (uint64_t(1) << std::min(kBits, bits - shift)) - 1;
        std::fill(hist.begin(), hist.end(), 0);
        bool one_digit = false;
#pragma omp parallel num_threads(threads) if (threads > 1)
        {
            const int t = omp_get_thread_num(), nn = omp_get_num_threads();
            const size_t lo = n * size_t(t) / size_t(nn), hi = n * size_t(t + 1) / size_t(nn);
            size_t* h = &hist[size_t(t) * kB];
            for (size_t i = lo; i < hi; ++i) ++h[(key[i] >> shift) & mask];
#pragma omp barrier
#pragma omp single
            {
                size_t sum = 0;
                for (size_t d = 0; d < size_t(kB); ++d) {
                    size_t here = 0;
                    for (size_t s = 0; s < size_t(nn); ++s) {
                        const size_t c = hist[s * kB + d];
                        hist[s * kB + d] = sum + here;
                        here += c;
                    }
                    if (here == n) one_digit = true;
                    sum += here;
                }
            }
            if (!one_digit)
                for (size_t i = lo; i < hi; ++i) {
                    const size_t to = h[(key[i] >> shift) & mask]++;
                    key2[to] = key[i];
                    idx2[to] = idx[i];
                }
        }
        if (!one_digit) std::swap(key, key2), std::swap(idx, idx2);
    }
    if (key == key_out) return;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int64_t i = 0; i < int64_t(n); ++i) key_out[i] = key[i], idx_out[i] = idx[i];
}

int Builder::split(const uint64_t* key, uint32_t lo, uint32_t hi, int level, uint32_t* end) {
    while (level < kKeyBits && digit(key[lo], level) == digit(key[hi - 1], level)) ++level;
    if (level == kKeyBits) return level;
    uint32_t at = lo;
    for (int d = 0; d < 8; ++d) {
        uint32_t a = at, b = hi;
        while (a < b) {
            const uint32_t mid = a + (b - a) / 2;
            if (digit(key[mid], level) <= d) a = mid + 1;
            else b = mid;
        }
        end[d] = at = a;
    }
    return level;
}

void Builder::add(uint32_t lo, uint32_t hi, int level, bool in_group) {
    const size_t id = nodes.size();
    nodes.push_back({lo, hi - lo, 0, true});
    if (!group) in_group = true;
    if (!in_group && hi - lo <= uint32_t(group)) {
        groups.push_back({lo, hi - lo});
        in_group = true;
    }
    uint32_t end[8];
    if (hi - lo > uint32_t(leaf) && (level = split(key, lo, hi, level, end)) < kKeyBits) {
        nodes[id].leaf = false;
        // octants 0 to 3, or 2 k and 2 k + 1, lie next to each other: one group when it can hold them together
        bool grouped[8];
        std::fill(grouped, grouped + 8, in_group);
        for (int w = 4; w >= 2; w /= 2)
            for (int d = 0; d < 8; d += w) {
                const uint32_t a = d ? end[d - 1] : lo, n = end[d + w - 1] - a;
                if (grouped[d] || !n || n > uint32_t(group)) continue;
                groups.push_back({a, n});
                std::fill(grouped + d, grouped + d + w, true);
            }
        for (int d = 0; d < 8; ++d)
            if (const uint32_t a = d ? end[d - 1] : lo; end[d] > a) add(a, end[d], level + 1, grouped[d]);
    } else if (!in_group) {   // particles at one place, more than a group holds
        groups.push_back({lo, hi - lo});
    }
    nodes[id].skip = uint32_t(nodes.size());
}

std::vector<Item> treepm::top_of_tree(const std::vector<uint64_t>& key, size_t most) {
    std::vector<Item> items;
    std::function<void(uint32_t, uint32_t, int, int)> descend = [&](uint32_t lo, uint32_t hi, int level, int depth) {
        const size_t id = items.size();
        items.push_back({lo, hi, level, depth, false, 0});
        uint32_t end[8];
        if (hi - lo > most && (level = Builder::split(key.data(), lo, hi, level, end)) < kKeyBits) {
            items[id].top = true;
            for (int d = 0; d < 8; ++d)
                if (const uint32_t a = d ? end[d - 1] : lo; end[d] > a) descend(a, end[d], level + 1, depth + 1);
        }
        items[id].end = items.size();
    };
    descend(0, uint32_t(key.size()), 0, 0);
    return items;
}

TreePm::TreePm(const Params& p, std::unique_ptr<GravityGpu> gpu) : p_(p) {
    if (!(p.box > 0.) || p.mesh < 8) throw std::runtime_error("the tree solver needs a box and a mesh of at least 8 cells");
    g_ = 1.5 * p.omega_m / (4. * M_PI);
    rs_ = p.asmth * p.box / p.mesh;
    rcut_ = p.rcut * rs_;
    if (rcut_ > 0.25 * p.box) throw std::runtime_error("the tree force reaches over a quarter of the box: take a finer mesh");
    const double w_max = 0.25 * p.rcut * p.rcut;
    std::vector<double> c = fit(w_max, h_exact);
    for (int d = 0; d < 3; ++d) {
        for (int k = 0; k <= kDeg; ++k) poly_.push_back(float(c[k]));
        for (int k = 0; k < kDeg; ++k) c[k] = c[k + 1] * (k + 1) * 2. / w_max;
        c[kDeg] = 0.;
    }
    // the mesh: the density and its potential in place, and one force component
    const size_t nm = size_t(p.mesh);
    rho_ = fftwf_alloc_real(nm * nm * 2 * (nm / 2 + 1));
    comp_ = fftwf_alloc_real(nm * nm * nm);
    if (!rho_ || !comp_) throw std::runtime_error("not enough memory for the " + std::to_string(p.mesh) + "^3 mesh");
    fwd_ = fftwf_plan_dft_r2c_3d(p.mesh, p.mesh, p.mesh, rho_, reinterpret_cast<fftwf_complex*>(rho_), FFTW_ESTIMATE);
    inv_ = fftwf_plan_dft_c2r_3d(p.mesh, p.mesh, p.mesh, reinterpret_cast<fftwf_complex*>(rho_), rho_, FFTW_ESTIMATE);
    if (gpu) gpu_ = std::make_unique<GpuTree>(std::move(gpu), gpu_params(), p.box, p.leaf);
}

TreePm::~TreePm() {
    if (fwd_) fftwf_destroy_plan(static_cast<fftwf_plan>(fwd_));
    if (inv_) fftwf_destroy_plan(static_cast<fftwf_plan>(inv_));
    if (rho_) fftwf_free(rho_);
    if (comp_) fftwf_free(comp_);
}

// ---------------------------------------------------------------- the tree

void TreePm::build() {
    const double t0 = now();
    if (gpu_) gpu_->gather(*this);
    const size_t n = size();
    const double box = p_.box, scale = double(1 << kKeyBits) / box;
    std::vector<uint64_t> key(n);
    std::vector<uint32_t> idx(n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); ++i) {
        uint32_t c[3];
        for (size_t d = 0; d < 3; ++d) {
            double& v = x[3 * size_t(i) + d];
            v -= box * std::floor(v / box);
            if (v >= box) v = 0.;
            c[d] = cell_of(v, scale);
        }
        key[size_t(i)] = key_of(c);
        idx[size_t(i)] = uint32_t(i);
    }
    {
        std::vector<uint64_t> key2(n);
        std::vector<uint32_t> idx2(n);
        radix_sort(key.data(), idx.data(), key2.data(), idx2.data(), n, 3 * kKeyBits, omp_get_max_threads());
    }
    permute(x, idx, 3);
    permute(p, idx, 3);
    permute(m, idx, 1);
    permute(h, idx, 1);
    permute(bin, idx, 1);
    permute(orig, idx, 1);
    permute(as, idx, 3);
    permute(al, idx, 3);
    std::vector<uint32_t>().swap(idx);
    since_ = 0.;
    if (gpu_) {
        try {
            gpu_->build(*this, key);
        } catch (const std::exception& e) {
            lose_gpu(e.what());
        }
    }
    if (!gpu_) cpu_build(key);
    ++stats.builds;
    stats.t_sort += now() - t0;
    if (!gpu_) moments();   // (a GPU's follow with the next forces)
}

void TreePm::cpu_build(const std::vector<uint64_t>& key) {
    // the top of the tree down to subtrees a thread builds on its own
    const std::vector<Item> items = top_of_tree(key, std::max<size_t>(size_t(std::max(p_.group, 64)), size() / (size_t(omp_get_max_threads()) * 32)));
    std::vector<Builder> part(items.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t k = 0; k < int64_t(items.size()); ++k) {
        const Item& it = items[size_t(k)];
        if (it.top) continue;
        Builder& b = part[size_t(k)];
        b.key = key.data(), b.leaf = p_.leaf, b.group = p_.group;
        b.nodes.reserve((it.hi - it.lo) / 4 + 16);
        b.add(it.lo, it.hi, it.level, false);
    }
    std::vector<uint32_t> at(items.size() + 1, 0), gat(items.size() + 1, 0);
    for (size_t k = 0; k < items.size(); ++k) {
        at[k + 1] = at[k] + (items[k].top ? 1u : uint32_t(part[k].nodes.size()));
        gat[k + 1] = gat[k] + uint32_t(part[k].groups.size());
    }
    node_.resize(at.back());
    quad_.resize(at.back());
    group_list_.resize(gat.back());
    block_.clear();
    top_.clear();
    for (size_t k = 0; k < items.size(); ++k) {
        if (items[k].top) {
            node_[at[k]].skip = at[items[k].end];
            node_[at[k]].first = items[k].lo;
            node_[at[k]].count = 0;
            top_.push_back(at[k]);
        } else {
            block_.push_back({at[k], at[k + 1]});
        }
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t kk = 0; kk < int64_t(items.size()); ++kk) {
        const size_t k = size_t(kk);
        for (size_t i = 0; i < part[k].nodes.size(); ++i) {
            const Builder::Range& r = part[k].nodes[i];
            Node& o = node_[at[k] + i];
            o.skip = at[k] + r.skip;
            o.first = r.first;
            o.count = r.leaf ? r.count : 0;
        }
        for (size_t i = 0; i < part[k].groups.size(); ++i)
            group_list_[gat[k] + i] = {part[k].groups[i].first, part[k].groups[i].second};
    }
}

void TreePm::refit() {
    ++stats.refits;
    if (gpu_) gpu_->refit(*this);
    else moments();
}

void TreePm::renew(int first_bin) {
    if (gpu_) {
        const double t0 = now(), moved = stats.t_move;
        try {
            stats.mended += double(gpu_->renew(*this, first_bin, p_.rebuild)) / double(size());
        } catch (const std::exception& e) {
            lose_gpu(e.what());
            return build();
        }
        ++stats.refits;
        stats.t_sort += now() - t0 - (stats.t_move - moved);
        return;
    }
    int64_t active = 0;
#pragma omp parallel for schedule(static) reduction(+ : active)
    for (int64_t i = 0; i < int64_t(size()); ++i) active += bin[size_t(i)] >= first_bin ? 1 : 0;
    since_ += double(active) / double(size());
    if (since_ > p_.rebuild) build();
    else refit();
}

int TreePm::finish(int first_bin, const std::function<int(const uint32_t*, size_t, size_t)>& f) {
    const double t0 = now();
    int top = 0;
    if (gpu_) {
        top = gpu_->finish(first_bin, f);
    } else {
#pragma omp parallel for schedule(dynamic, 1) reduction(max : top)
        for (int64_t lo = 0; lo < int64_t(size()); lo += kShare) top = std::max(top, f(nullptr, size_t(lo), std::min(size(), size_t(lo + kShare))));
    }
    stats.t_move += now() - t0;
    return top;
}

void TreePm::lose_gpu(const std::string& why) {
    gpu_lost = why;
    gpu_->gather(*this);
    gpu_.reset();
}

const GravityGpu* TreePm::gpu() const { return gpu_ ? &gpu_->gpu() : nullptr; }

void TreePm::node_moments(uint32_t i) {
    Node& o = node_[i];
    double mass = 0., c[3] = {0., 0., 0.};
    float soft = 0.f;
    Quad& q = quad_[i];
    double s[6] = {0., 0., 0., 0., 0., 0.}, b = 0.;
    if (o.count) {
        const size_t lo = o.first, hi = lo + o.count;
        for (size_t j = lo; j < hi; ++j) {
            mass += m[j];
            for (int d = 0; d < 3; ++d) c[d] += m[j] * x[3 * j + d];
            soft = std::max(soft, h[j]);
        }
        for (double& v : c) v /= mass;
        for (size_t j = lo; j < hi; ++j) {
            const double dx = x[3 * j] - c[0], dy = x[3 * j + 1] - c[1], dz = x[3 * j + 2] - c[2], w = m[j];
            s[0] += w * dx * dx, s[1] += w * dy * dy, s[2] += w * dz * dz;
            s[3] += w * dx * dy, s[4] += w * dx * dz, s[5] += w * dy * dz;
            b = std::max(b, dx * dx + dy * dy + dz * dz);
        }
        b = std::sqrt(b);
    } else {
        for (uint32_t k = i + 1; k < o.skip; k = node_[k].skip) {
            const Node& e = node_[k];
            mass += e.m;
            for (int d = 0; d < 3; ++d) c[d] += double(e.m) * e.c[d];
            soft = std::max(soft, e.h);
        }
        for (double& v : c) v /= mass;
        for (uint32_t k = i + 1; k < o.skip; k = node_[k].skip) {
            const Node& e = node_[k];
            const double dx = e.c[0] - c[0], dy = e.c[1] - c[1], dz = e.c[2] - c[2], w = e.m;
            const Quad& f = quad_[k];
            s[0] += f[0] + w * dx * dx, s[1] += f[1] + w * dy * dy, s[2] += f[2] + w * dz * dz;
            s[3] += f[3] + w * dx * dy, s[4] += f[4] + w * dx * dz, s[5] += f[5] + w * dy * dz;
            b = std::max(b, std::sqrt(dx * dx + dy * dy + dz * dz) + e.b);
        }
    }
    for (int d = 0; d < 3; ++d) o.c[d] = c[d];
    for (int k = 0; k < 6; ++k) q[k] = float(s[k]);
    o.m = float(mass);
    o.b = float(b * (1. + 1e-6));
    o.h = soft;
}

void TreePm::moments() {
    const double t0 = now(), box = p_.box;
    double stray = 0.;   // how far particles have left the box since they were wrapped
#pragma omp parallel for schedule(static) reduction(max : stray)
    for (int64_t i = 0; i < int64_t(x.size()); ++i) stray = std::max(stray, std::max(-x[size_t(i)], x[size_t(i)] - box));
    stray_ = stray;
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t k = 0; k < int64_t(block_.size()); ++k)
        for (uint32_t i = block_[size_t(k)].hi; i-- > block_[size_t(k)].lo;) node_moments(i);
    for (size_t k = top_.size(); k-- > 0;) node_moments(top_[k]);
    stats.t_moments += now() - t0;
}

// ---------------------------------------------------------------- the short-range force

namespace {

struct Lists {   // a group's interaction lists, positions about the group's centre
    std::vector<float> x, y, z, m, h;                               // particles inside someone's softening length
    std::vector<float> fx, fy, fz, fm;                              // the other particles
    std::vector<float> cx, cy, cz, cm, q0, q1, q2, q3, q4, q5;      // nodes
    size_t near = 0, far = 0, cells = 0;
    struct Leaf {
        float x, y, z, b;      // the sphere around it
        uint32_t first, count; // its particles in the lists above
    };
    std::vector<Leaf> near_leaf, far_leaf;
    void clear() {
        near = far = cells = 0;
        near_leaf.clear();
        far_leaf.clear();
    }
    void reserve_far(size_t n) {
        if (fx.size() < n + 16)
            for (auto* v : {&fx, &fy, &fz, &fm}) v->resize(n + n / 2 + 16);
    }
    void reserve_near(size_t n) {
        if (x.size() < n + 16)
            for (auto* v : {&x, &y, &z, &m, &h}) v->resize(n + n / 2 + 16);
    }
    void reserve_cells(size_t n) {
        if (cx.size() < n)
            for (auto* v : {&cx, &cy, &cz, &cm, &q0, &q1, &q2, &q3, &q4, &q5}) v->resize(n + n / 2);
    }
};

// n floats, in whole runs of 16 (the lists have that much room behind them)
inline void copy_run(const float* __restrict from, float* __restrict to, size_t n) {
    for (size_t i = 0; i < n; i += 16)
        for (size_t j = 0; j < 16; ++j) to[i + j] = from[i + j];
}

struct Poly {
    float c[kDeg + 1];
    explicit Poly(const float* p) { std::copy(p, p + kDeg + 1, c); }
};
#define LAMINA_HORNER(P, T) \
    (((((((((((P).c[10] * (T) + (P).c[9]) * (T) + (P).c[8]) * (T) + (P).c[7]) * (T) + (P).c[6]) * (T) + \
    (P).c[5]) * (T) + (P).c[4]) * (T) + (P).c[3]) * (T) + (P).c[2]) * (T) + (P).c[1]) * (T) + (P).c[0])
#define LAMINA_HORNER1(P, T) \
    ((((((((((P).c[9] * (T) + (P).c[8]) * (T) + (P).c[7]) * (T) + (P).c[6]) * (T) + (P).c[5]) * (T) + \
    (P).c[4]) * (T) + (P).c[3]) * (T) + (P).c[2]) * (T) + (P).c[1]) * (T) + (P).c[0])
#define LAMINA_HORNER2(P, T) \
    (((((((((P).c[8] * (T) + (P).c[7]) * (T) + (P).c[6]) * (T) + (P).c[5]) * (T) + (P).c[4]) * (T) + \
    (P).c[3]) * (T) + (P).c[2]) * (T) + (P).c[1]) * (T) + (P).c[0])
static_assert(kDeg == 10, "the polynomials (H and its two derivatives) are written out for this degree");

struct Split {   // the constants of the long-range part
    float rc2, tw, b3, b5x2, b7x4;   // range^2, t = r^2 tw - 1, b^3, 2 b^5, 4 b^7
};

void sum_far(size_t n, const float* __restrict sx, const float* __restrict sy, const float* __restrict sz,
             const float* __restrict sm, float xi, float yi, float zi, const Poly& h, const Split& k, float* __restrict acc) {
    float ax = 0.f, ay = 0.f, az = 0.f;
    const Poly H = h;
    const Split K = k;
#pragma omp simd reduction(+ : ax, ay, az)
    for (size_t j = 0; j < n; ++j) {
        const float dx = sx[j] - xi, dy = sy[j] - yi, dz = sz[j] - zi;
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float t = r2 * K.tw - 1.f;
        const float ri = 1.f / std::sqrt(r2), r3 = ri * ri * ri;
        const float f = r2 < K.rc2 ? sm[j] * (r3 - K.b3 * LAMINA_HORNER(H, t)) : 0.f;
        ax += f * dx;
        ay += f * dy;
        az += f * dz;
    }
    acc[0] += ax, acc[1] += ay, acc[2] += az;
}

void sum_near(size_t n, const float* __restrict sx, const float* __restrict sy, const float* __restrict sz,
              const float* __restrict sm, const float* __restrict sh, float xi, float yi, float zi, float hi, const Poly& h,
              const Split& k, float* __restrict acc) {
    float ax = 0.f, ay = 0.f, az = 0.f;
    const Poly H = h;
    const Split K = k;
#pragma omp simd reduction(+ : ax, ay, az)
    for (size_t j = 0; j < n; ++j) {
        const float dx = sx[j] - xi, dy = sy[j] - yi, dz = sz[j] - zi;
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float t = r2 * K.tw - 1.f;
        const float hh = sh[j] > hi ? sh[j] : hi, hinv = 1.f / hh, h3 = hinv * hinv * hinv;
        const float r = std::sqrt(r2), u = r * hinv, u2 = u * u;
        // Gadget's spline kernel (Springel, Yoshida & White 2001)
        const float inner = h3 * (10.666666667f + u2 * (32.f * u - 38.4f));
        const float us = u > 0.25f ? u : 0.25f, ui = 1.f / us;   // (us = u wherever the outer forms are used)
        const float outer = h3 * (21.333333333f - 48.f * us + 38.4f * us * us - 10.666666667f * us * us * us -
                                  0.066666667f * ui * ui * ui);
        const float newton = h3 * ui * ui * ui;
        const float r3 = u < 0.5f ? inner : u < 1.f ? outer : newton;
        const float f = r2 < K.rc2 ? sm[j] * (r3 - K.b3 * LAMINA_HORNER(H, t)) : 0.f;
        ax += f * dx;
        ay += f * dy;
        az += f * dz;
    }
    acc[0] += ax, acc[1] += ay, acc[2] += az;
}

void sum_cells(size_t n, const Lists& l, float xi, float yi, float zi, const Poly& h0, const Poly& h1, const Poly& h2,
               const Split& k, float* __restrict acc) {
    float ax = 0.f, ay = 0.f, az = 0.f;
    const Poly H = h0, Hp = h1, Hpp = h2;
    const Split K = k;
    const float *__restrict sx = l.cx.data(), *__restrict sy = l.cy.data(), *__restrict sz = l.cz.data(), *__restrict sm = l.cm.data();
    const float *__restrict q0 = l.q0.data(), *__restrict q1 = l.q1.data(), *__restrict q2 = l.q2.data(),
                *__restrict q3 = l.q3.data(), *__restrict q4 = l.q4.data(), *__restrict q5 = l.q5.data();
#pragma omp simd reduction(+ : ax, ay, az)
    for (size_t j = 0; j < n; ++j) {
        // x from the node to the particle is minus d
        const float dx = sx[j] - xi, dy = sy[j] - yi, dz = sz[j] - zi;
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float t = r2 * K.tw - 1.f;
        const float ri = 1.f / std::sqrt(r2), ri2 = ri * ri, r3 = ri * ri2, r5 = r3 * ri2, r7 = r5 * ri2;
        const float d1 = K.b3 * LAMINA_HORNER(H, t) - r3;
        const float d2 = 3.f * r5 + K.b5x2 * LAMINA_HORNER1(Hp, t);
        const float d3 = K.b7x4 * LAMINA_HORNER2(Hpp, t) - 15.f * r7;
        const float qx = q0[j] * dx + q3[j] * dy + q4[j] * dz;
        const float qy = q3[j] * dx + q1[j] * dy + q5[j] * dz;
        const float qz = q4[j] * dx + q5[j] * dy + q2[j] * dz;
        const float tr = q0[j] + q1[j] + q2[j], xqx = qx * dx + qy * dy + qz * dz;
        const float in = r2 < K.rc2 ? -1.f : 0.f;
        const float f = in * (sm[j] * d1 + 0.5f * tr * d2 + 0.5f * xqx * d3), g = in * d2;
        ax += f * dx + g * qx;
        ay += f * dy + g * qy;
        az += f * dz + g * qz;
    }
    acc[0] += ax, acc[1] += ay, acc[2] += az;
}

}  // namespace

void TreePm::begin_short_forces(int first_bin) {
    double t0 = now();
    first_bin_ = first_bin;
    if (gpu_) {
        try {
            gpu_->moments(*this);
            stats.t_moments += now() - t0, t0 = now();
            gpu_->begin_forces(*this, first_bin);
        } catch (const std::exception& e) {
            lose_gpu(e.what());
            build();
        }
    }
    if (!gpu_) cpu_short_forces(first_bin);
    stats.t_walk += now() - t0;
}

void TreePm::end_short_forces() {
    if (!gpu_) return;
    const double t0 = now();
    try {
        gpu_->end_forces(*this);
    } catch (const std::exception& e) {
        lose_gpu(e.what());
        build();
        cpu_short_forces(first_bin_);
    }
    stats.t_walk += now() - t0;
}

GravParams TreePm::gpu_params() const {
    GravParams q{};
    const double b = 0.5 / rs_, unit = p_.box / 4294967296.;
    q.unit = float(unit), q.per_unit = float(1. / unit);
    q.rcut = float(rcut_), q.rc2 = float(rcut_ * rcut_);
    q.tw = float(2. * b * b / (0.25 * p_.rcut * p_.rcut)), q.b3 = float(b * b * b);
    q.b5x2 = float(2. * std::pow(b, 5)), q.b7x4 = float(4. * std::pow(b, 7));
    q.theta2 = float(p_.theta * p_.theta), q.err = float(p_.alpha / g_), q.g = float(g_), q.half_box = float(0.5 * p_.box);
    if (p_.rcut > 6.) throw std::runtime_error("a GPU's polynomials hold up to a tree force of 6 r_s");
    static_assert(std::size(q.h0) == kGpuDeg[0] + 1 && std::size(q.h1) == kGpuDeg[1] + 1 && std::size(q.h2) == kGpuDeg[2] + 1);
    float* const to[3] = {q.h0, q.h1, q.h2};
    for (int d = 0; d < 3; ++d) {
        const std::vector<double> c = short_fit(0.25 * p_.rcut * p_.rcut, d, kGpuDeg[d]);
        std::copy(c.begin(), c.end(), to[d]);
    }
    return q;
}

void TreePm::cpu_short_forces(int first_bin) {
    const double box = p_.box, rc = rcut_;
    const Poly h0(&poly_[0]), h1(&poly_[kDeg + 1]), h2(&poly_[2 * (kDeg + 1)]);
    const double b = 0.5 / rs_;
    const Split k{float(rc * rc), float(2. * b * b / (0.25 * p_.rcut * p_.rcut)), float(b * b * b), float(2. * std::pow(b, 5)),
                  float(4. * std::pow(b, 7))};
    const float gg = float(g_);
    const float rcf = float(rc * (1. + 1e-6));
    const double theta2 = p_.theta * p_.theta, big = 0.2 * box - 0.5 * rc;
    double targets = 0., pp = 0., pc = 0., opened = 0.;
#pragma omp parallel reduction(+ : targets, pp, pc, opened)
    {
        Lists l, t;
        std::vector<uint32_t> active;
#pragma omp for schedule(dynamic, 16)
        for (int64_t gi = 0; gi < int64_t(group_list_.size()); ++gi) {
            const Group& g = group_list_[size_t(gi)];
            active.clear();
            double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300}, amin = 1e300;
            float hmax = 0.f;
            for (uint32_t i = g.first; i < g.first + g.count; ++i) {
                if (bin[i] < first_bin) continue;
                active.push_back(i);
                double a2 = 0.;
                for (int d = 0; d < 3; ++d) {
                    lo[d] = std::min(lo[d], x[3 * size_t(i) + d]);
                    hi[d] = std::max(hi[d], x[3 * size_t(i) + d]);
                    const double a = as[3 * size_t(i) + d] + al[3 * size_t(i) + d];
                    a2 += a * a;
                }
                amin = std::min(amin, a2);
                hmax = std::max(hmax, h[i]);
            }
            if (active.empty()) continue;
            const double err = p_.alpha * std::sqrt(amin) / g_;   // (0 on a first force: only the theta test then, below)
            double c[3], half[3];
            for (int d = 0; d < 3; ++d) c[d] = 0.5 * (lo[d] + hi[d]), half[d] = 0.5 * (hi[d] - lo[d]);

            // a group whose reach stays inside the box meets no periodic images
            bool inside = true;
            for (int d = 0; d < 3; ++d) inside = inside && lo[d] - rc - stray_ > 0. && hi[d] + rc + stray_ < box;

            // ---- the walk
            l.clear();
            const uint32_t end = uint32_t(node_.size());
            uint32_t i = 0;
            while (i < end) {
                const Node& o = node_[i];
                opened += 1.;
                double d2 = 0., sh[3] = {0., 0., 0.};
                for (int d = 0; d < 3; ++d) {
                    double w = o.c[d] - c[d];
                    if (!inside) {
                        const double near = wrap_near(w, box);
                        sh[d] = near - w;   // the shift of its nearest image
                        w = near;
                    }
                    const double e = std::max(0., std::abs(w) - half[d]);
                    d2 += e * e;
                }
                const double nb = o.b;
                if (inside || nb < big) {   // (a larger node has no one nearest image: opened)
                    const double reach = rc + nb;
                    if (d2 > reach * reach) {
                        i = o.skip;
                        continue;
                    }
                    if (!(o.count && o.count <= 3) && nb * nb < theta2 * d2) {
                        const double d1 = std::sqrt(d2);
                        const bool fine = err > 0. ? o.m * nb * nb * nb < err * d2 * d2 * d1 : nb * nb < 0.16 * d2;
                        if (fine && d1 - nb > std::max(o.h, hmax)) {
                            l.reserve_cells(l.cells + 1);
                            const size_t n = l.cells++;
                            const Quad& q = quad_[i];
                            l.cx[n] = float(o.c[0] + sh[0] - c[0]), l.cy[n] = float(o.c[1] + sh[1] - c[1]), l.cz[n] = float(o.c[2] + sh[2] - c[2]);
                            l.cm[n] = o.m;
                            l.q0[n] = q[0], l.q1[n] = q[1], l.q2[n] = q[2], l.q3[n] = q[3], l.q4[n] = q[4], l.q5[n] = q[5];
                            i = o.skip;
                            continue;
                        }
                    }
                }
                if (o.count) {       // a leaf's particles
                    const size_t f = o.first, cnt = o.count;
                    const bool wide = !inside && !(nb < big);
                    const double d1 = std::sqrt(d2), r1[3] = {o.c[0] + sh[0] - c[0], o.c[1] + sh[1] - c[1], o.c[2] + sh[2] - c[2]};
                    if (wide || d1 - nb <= std::max(o.h, hmax)) {
                        l.reserve_near(l.near + cnt);
                        for (size_t j = 0; j < cnt; ++j) {
                            const size_t s = f + j, n = l.near + j;
                            double r[3];
                            for (int d = 0; d < 3; ++d) r[d] = wide ? wrap_near(x[3 * s + d] - c[d], box) : x[3 * s + d] + sh[d] - c[d];
                            l.x[n] = float(r[0]), l.y[n] = float(r[1]), l.z[n] = float(r[2]);
                            l.m[n] = m[s];
                            l.h[n] = h[s];
                        }
                        l.near_leaf.push_back({float(r1[0]), float(r1[1]), float(r1[2]), wide ? 1e6f : o.b, uint32_t(l.near), uint32_t(cnt)});
                        l.near += cnt;
                    } else {
                        l.reserve_far(l.far + cnt);
                        const double s0 = sh[0] - c[0], s1 = sh[1] - c[1], s2 = sh[2] - c[2];
                        const double* __restrict xs = &x[3 * f];
                        const float* __restrict ms = &m[f];
                        float *__restrict fx = &l.fx[l.far], *__restrict fy = &l.fy[l.far], *__restrict fz = &l.fz[l.far], *__restrict fm = &l.fm[l.far];
                        for (size_t j = 0; j < cnt; ++j) {
                            fx[j] = float(xs[3 * j] + s0), fy[j] = float(xs[3 * j + 1] + s1), fz[j] = float(xs[3 * j + 2] + s2);
                            fm[j] = ms[j];
                        }
                        l.far_leaf.push_back({float(r1[0]), float(r1[1]), float(r1[2]), o.b, uint32_t(l.far), uint32_t(cnt)});
                        l.far += cnt;
                    }
                    i = o.skip;
                } else {
                    ++i;
                }
            }

            // ---- the sums: a few neighbours at a time, with the leaves that come within their reach
            const size_t na = active.size();
            for (size_t s0 = 0; s0 < na; s0 += kFew) {
                const size_t few = std::min(kFew, na - s0);
                float xt[kFew], yt[kFew], zt[kFew], u[3] = {1e30f, 1e30f, 1e30f}, v[3] = {-1e30f, -1e30f, -1e30f};
                for (size_t j = 0; j < few; ++j) {
                    const size_t q = active[s0 + j];
                    xt[j] = float(x[3 * q] - c[0]), yt[j] = float(x[3 * q + 1] - c[1]), zt[j] = float(x[3 * q + 2] - c[2]);
                    u[0] = std::min(u[0], xt[j]), u[1] = std::min(u[1], yt[j]), u[2] = std::min(u[2], zt[j]);
                    v[0] = std::max(v[0], xt[j]), v[1] = std::max(v[1], yt[j]), v[2] = std::max(v[2], zt[j]);
                }
                const auto reached = [&](const Lists::Leaf& e) {
                    const float dx = std::max(0.f, std::max(u[0] - e.x, e.x - v[0])), dy = std::max(0.f, std::max(u[1] - e.y, e.y - v[1])),
                                dz = std::max(0.f, std::max(u[2] - e.z, e.z - v[2])), reach = rcf + e.b;
                    return dx * dx + dy * dy + dz * dz < reach * reach;
                };
                t.reserve_far(l.far + 1);
                t.reserve_near(l.near + 1);
                t.near = t.far = 0;
                for (const Lists::Leaf& e : l.far_leaf) {
                    if (!reached(e)) continue;
                    copy_run(&l.fx[e.first], &t.fx[t.far], e.count), copy_run(&l.fy[e.first], &t.fy[t.far], e.count);
                    copy_run(&l.fz[e.first], &t.fz[t.far], e.count), copy_run(&l.fm[e.first], &t.fm[t.far], e.count);
                    t.far += e.count;
                }
                for (const Lists::Leaf& e : l.near_leaf) {
                    if (!reached(e)) continue;
                    copy_run(&l.x[e.first], &t.x[t.near], e.count), copy_run(&l.y[e.first], &t.y[t.near], e.count);
                    copy_run(&l.z[e.first], &t.z[t.near], e.count), copy_run(&l.m[e.first], &t.m[t.near], e.count);
                    copy_run(&l.h[e.first], &t.h[t.near], e.count);
                    t.near += e.count;
                }
                for (size_t j = 0; j < few; ++j) {
                    const size_t q = active[s0 + j];
                    float a[3] = {0.f, 0.f, 0.f};
                    sum_far(t.far, t.fx.data(), t.fy.data(), t.fz.data(), t.fm.data(), xt[j], yt[j], zt[j], h0, k, a);
                    sum_near(t.near, t.x.data(), t.y.data(), t.z.data(), t.m.data(), t.h.data(), xt[j], yt[j], zt[j], h[q], h0, k, a);
                    sum_cells(l.cells, l, xt[j], yt[j], zt[j], h0, h1, h2, k, a);
                    for (int d = 0; d < 3; ++d) as[3 * q + d] = gg * a[d];
                }
                pp += double(few) * double(t.far + t.near);
            }
            targets += double(na), pc += double(na) * double(l.cells);
        }
    }
    stats.targets += targets, stats.pp += pp, stats.pc += pc, stats.opened += opened;
}

// ---------------------------------------------------------------- the mesh

void TreePm::long_forces(const std::array<double, 3>& offset) {
    const double t0 = now();
    const int nm = p_.mesh, nz = nm / 2 + 1;
    const size_t pad = 2 * size_t(nz), row = size_t(nm);
    const int64_t n = int64_t(size());
    const double inv_h = nm / p_.box;
    std::fill(rho_, rho_ + row * row * pad, 0.f);
    // triangular-shaped clouds: the nearest node and the weights of it and its two neighbours on an axis
    auto cloud = [&](double v, double off, int64_t& i, float* w) {
        double u = v * inv_h + off;
        const double r = std::floor(u + 0.5);
        i = int64_t(r);
        const float f = float(u - r);
        w[0] = 0.5f * (0.5f - f) * (0.5f - f);
        w[1] = 0.75f - f * f;
        w[2] = 0.5f * (0.5f + f) * (0.5f + f);
    };
    auto wrap = [&](int64_t i) { i %= nm; return size_t(i < 0 ? i + nm : i); };
    const float inv_cell = float(inv_h * inv_h * inv_h);   // a mass (a volume at the mean density) in mean cell masses

    // the particles in tree order: a run of them fills a small patch of the mesh, summed on its own and then added, so
    // that threads do not wait for each other at the few cells of a cluster's centre
    constexpr int64_t kRun = 2048;
#pragma omp parallel
    {
        std::vector<float> patch;
#pragma omp for schedule(dynamic, 8)
        for (int64_t lo = 0; lo < n; lo += kRun) {
            const int64_t hi = std::min(n, lo + kRun);
            int64_t a[3] = {INT64_MAX, INT64_MAX, INT64_MAX}, b[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
            for (int64_t q = lo; q < hi; ++q)
                for (int d = 0; d < 3; ++d) {
                    const int64_t i = int64_t(std::floor(x[3 * size_t(q) + d] * inv_h + offset[d] + 0.5));
                    a[d] = std::min(a[d], i - 1);
                    b[d] = std::max(b[d], i + 1);
                }
            const int64_t s0 = b[0] - a[0] + 1, s1 = b[1] - a[1] + 1, s2 = b[2] - a[2] + 1;
            const bool small = double(s0) * double(s1) * double(s2) <= 32768.;
            if (small) patch.assign(size_t(s0 * s1 * s2), 0.f);
            for (int64_t q = lo; q < hi; ++q) {
                int64_t i[3];
                float w[3][3];
                for (int d = 0; d < 3; ++d) cloud(x[3 * size_t(q) + d], offset[d], i[d], w[d]);
                const float mass = m[size_t(q)] * inv_cell;
                for (int u = 0; u < 3; ++u)
                    for (int v = 0; v < 3; ++v) {
                        const float wuv = mass * w[0][u] * w[1][v];
                        if (small) {
                            float* c = &patch[size_t(((i[0] + u - 1 - a[0]) * s1 + (i[1] + v - 1 - a[1])) * s2 + (i[2] - 1 - a[2]))];
                            for (int t = 0; t < 3; ++t) c[t] += wuv * w[2][t];
                        } else {
                            float* c = rho_ + (wrap(i[0] + u - 1) * row + wrap(i[1] + v - 1)) * pad;
                            for (int t = 0; t < 3; ++t) {
                                float& cell = c[wrap(i[2] + t - 1)];
#pragma omp atomic
                                cell += wuv * w[2][t];
                            }
                        }
                    }
            }
            if (small)
                for (int64_t u = 0; u < s0; ++u)
                    for (int64_t v = 0; v < s1; ++v) {
                        float* c = rho_ + (wrap(a[0] + u) * row + wrap(a[1] + v)) * pad;
                        const float* s = &patch[size_t((u * s1 + v) * s2)];
                        for (int64_t t = 0; t < s2; ++t) {
                            float& cell = c[wrap(a[2] + t)];
#pragma omp atomic
                            cell += s[t];
                        }
                    }
        }
    }
    fftwf_execute(static_cast<fftwf_plan>(fwd_));

    // the potential: -1.5 Omega_m delta / k^2, the split's exp(-k^2 r_s^2), both clouds' windows taken out
    const double kf = 2. * M_PI / p_.box, norm = 1.5 * p_.omega_m / (double(nm) * nm * nm);
    // of an axis: k, exp(-k^2 r_s^2) / window^2, and k times the k the four-point difference below makes of it (dividing by
    // the sum of these instead of by k^2 gives the waves of 4 to 8 cells their full force)
    std::vector<double> k1(static_cast<size_t>(nm)), damp(static_cast<size_t>(nm)), kd(static_cast<size_t>(nm));
    for (int i = 0; i < nm; ++i) {
        const int s = i <= nm / 2 ? i : i - nm;
        k1[size_t(i)] = kf * s;
        const double y = M_PI * s / nm, sinc = s ? std::sin(y) / y : 1.;
        damp[size_t(i)] = std::exp(-k1[size_t(i)] * k1[size_t(i)] * rs_ * rs_) / std::pow(sinc, 6);
        const double t = 2. * y;
        kd[size_t(i)] = k1[size_t(i)] * (8. * std::sin(t) - std::sin(2. * t)) / 6. * nm / p_.box;
    }
    auto* dk = reinterpret_cast<fftwf_complex*>(rho_);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < nm; ++i)
        for (int j = 0; j < nm; ++j) {
            fftwf_complex* c = dk + (size_t(i) * row + size_t(j)) * size_t(nz);
            const double kij = kd[size_t(i)] + kd[size_t(j)], dij = norm * damp[size_t(i)] * damp[size_t(j)];
            for (int l = 0; l < nz; ++l) {
                const double k2 = kij + kd[size_t(l)];
                const float f = k2 > 1e-6 * kf * kf ? float(-dij * damp[size_t(l)] / k2) : 0.f;
                c[l][0] *= f;
                c[l][1] *= f;
            }
        }
    fftwf_execute(static_cast<fftwf_plan>(inv_));

    // each component: minus the potential's four-point difference on the mesh, then the clouds' mean of it
    const float d1 = float(2. / 3. * inv_h), d2 = float(1. / 12. * inv_h);
    for (int dim = 0; dim < 3; ++dim) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < nm; ++i) {
            const size_t ip = size_t(i + 1) % row, im = size_t(i + nm - 1) % row, ip2 = size_t(i + 2) % row, im2 = size_t(i + nm - 2) % row;
            for (int j = 0; j < nm; ++j) {
                const float* c = rho_ + (size_t(i) * row + size_t(j)) * pad;
                float* out = comp_ + (size_t(i) * row + size_t(j)) * row;
                if (dim == 2) {
                    for (int l = 0; l < nm; ++l) {
                        const int lp = l + 1 < nm ? l + 1 : 0, lm = l ? l - 1 : nm - 1, lp2 = l + 2 < nm ? l + 2 : l + 2 - nm, lm2 = l > 1 ? l - 2 : l - 2 + nm;
                        out[l] = -(d1 * (c[lp] - c[lm]) - d2 * (c[lp2] - c[lm2]));
                    }
                    continue;
                }
                const float *a, *b, *a2, *b2;
                if (dim == 0) {
                    a = rho_ + (ip * row + size_t(j)) * pad, b = rho_ + (im * row + size_t(j)) * pad;
                    a2 = rho_ + (ip2 * row + size_t(j)) * pad, b2 = rho_ + (im2 * row + size_t(j)) * pad;
                } else {
                    const size_t jp = size_t(j + 1) % row, jm = size_t(j + nm - 1) % row, jp2 = size_t(j + 2) % row, jm2 = size_t(j + nm - 2) % row;
                    const float* plane = rho_ + size_t(i) * row * pad;
                    a = plane + jp * pad, b = plane + jm * pad, a2 = plane + jp2 * pad, b2 = plane + jm2 * pad;
                }
#pragma omp simd
                for (int l = 0; l < nm; ++l) out[l] = -(d1 * (a[l] - b[l]) - d2 * (a2[l] - b2[l]));
            }
        }
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < n; ++q) {
            int64_t i[3];
            float w[3][3];
            for (int d = 0; d < 3; ++d) cloud(x[3 * size_t(q) + d], offset[d], i[d], w[d]);
            const size_t c0 = wrap(i[2] - 1), c1 = wrap(i[2]), c2 = wrap(i[2] + 1);
            float s = 0.f;
            for (int u = 0; u < 3; ++u)
                for (int v = 0; v < 3; ++v) {
                    const float* c = comp_ + (wrap(i[0] + u - 1) * row + wrap(i[1] + v - 1)) * row;
                    s += w[0][u] * w[1][v] * (w[2][0] * c[c0] + w[2][1] * c[c1] + w[2][2] * c[c2]);
                }
            al[3 * size_t(q) + size_t(dim)] = s;
        }
    }
    stats.t_mesh += now() - t0;
}

}  // namespace lamina
