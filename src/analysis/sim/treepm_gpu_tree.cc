// The tree solver's GPU side (treepm_gpu_tree.h).
#include "treepm_gpu_tree.h"

#include <cmath>
#include <numeric>
#include <stdexcept>

#include <omp.h>

#include "treepm.h"

namespace lamina {

using namespace treepm;

namespace {

constexpr size_t kFewest = 8;               // particles in a group, when there are more to come
constexpr int64_t kShare = 4096;            // forces a thread takes at a time, at least: a Mac's cores run at two speeds
constexpr double kWorn = 2.;                // forces a particle after which a block is built again when others are

}  // namespace

GpuTree::GpuTree(std::unique_ptr<GravityGpu> gpu, const GravParams& constants, double box, int leaf)
    : gpu_(std::move(gpu)), constants_(constants), box_(box), leaf_(leaf) {}

void GpuTree::make_block(size_t k, const uint64_t* key) {
    Builder b{key, leaf_, 0, {}, {}};
    b.nodes.swap(block_[k].nodes);
    b.nodes.clear();
    const uint32_t count = item_[k].hi - item_[k].lo;
    if (count) b.add(0, count, item_[k].level, false);
    block_[k].nodes.swap(b.nodes);
    block_[k].since = 0.;
}

template <class F>
void GpuTree::each_block(const F& f) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t k = 0; k < int64_t(item_.size()); ++k)
        if (!item_[size_t(k)].top && item_[size_t(k)].hi > item_[size_t(k)].lo) f(size_t(k));
}

void GpuTree::build(TreePm& s, const std::vector<uint64_t>& key) {
    const size_t n = key.size();
    way_ = 0.;
    for (Block& b : block_) b.at = 0.;
    order_.resize(n), join_.resize(n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(n); ++i) {
        order_[size_t(i)] = uint32_t(i);
        join_[size_t(i)] = i ? uint8_t(shared_levels(key[size_t(i)], key[size_t(i) - 1])) : 0;
    }
    std::vector<Item> items = top_of_tree(key, std::max<size_t>(64, n / (size_t(omp_get_max_threads()) * 32)));
    block_.resize(items.size());
    item_.swap(items);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t kk = 0; kk < int64_t(item_.size()); ++kk) {
        const size_t k = size_t(kk);
        Block& b = block_[k];
        const int inside = 3 * (kKeyBits - item_[k].level);
        b.cell = key[item_[k].lo] >> inside << inside;
        for (int d = 0; d < 3; ++d) {
            b.corner[d] = 0;
            for (int bit = 0; bit < kKeyBits; ++bit) b.corner[d] |= uint32_t(b.cell >> (3 * bit + 2 - d) & 1) << bit;
        }
        if (item_[k].top) b.nodes.clear();
        else make_block(k, &key[item_[k].lo]);
    }
    fresh_ = 0.;
    place_ = room<GravParticle>(GravityGpu::kParticles, n);
    refit(s);
    settle(s);
}

// ---------------------------------------------------------------- the particles' ways

// (2^40, a whole number of boxes, keeps the sum positive: the conversion then rounds to the nearest)
inline GravParticle GpuTree::seen(const double* x, float m) const {
    const double scale = 4294967296. / box_;
    GravParticle g;
    for (size_t d = 0; d < 3; ++d) g.x[d] = uint32_t(int64_t(x[d] * scale + 1099511627776.5));
    g.m = m;
    return g;
}

void GpuTree::look(TreePm& s, size_t k, double drift) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    float p2 = 0.f;
    int bin = 0;
    for (size_t j = item_[k].lo; j < item_[k].hi; ++j) {
        const size_t i = order_[j];
        double* x = &s.x[3 * i];
        const float* p = &s.p[3 * i];
        for (int d = 0; d < 3; ++d) {
            x[d] += p[d] * drift;
            lo[d] = std::min(lo[d], x[d]), hi[d] = std::max(hi[d], x[d]);
        }
        place_[j] = seen(x, s.m[i]);
        p2 = std::max(p2, p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        bin = std::max(bin, int(s.bin[i]));
    }
    Block& b = block_[k];
    for (int d = 0; d < 3; ++d) b.middle[d] = 0.5 * (lo[d] + hi[d]), b.half[d] = 0.5 * (hi[d] - lo[d]);
    b.fastest = std::sqrt(double(p2)) * (1. + 1e-6), b.bin = bin, b.placed = true;
}

void GpuTree::move(TreePm& s, size_t k) {
    if (block_[k].at == way_) return;
    look(s, k, way_ - block_[k].at);
    block_[k].at = way_;
}

void GpuTree::gather(TreePm& s) {
    each_block([&](size_t k) { move(s, k); });
}

void GpuTree::refit(TreePm& s) {
    each_block([&](size_t k) { move(s, k), look(s, k, 0.); });
    moments_due_ = true;
}

// Those with a particle of bin >= first_bin had forces at the end of the last step, so they are where they should be. With
// bin 0 a base step begins: the long-range kick has changed every p, and every bin is new.
void GpuTree::push(TreePm& s, int first_bin, const float* kick, double dr) {
    each_block([&](size_t k) {
        Block& b = block_[k];
        if (first_bin > 0 && b.bin < first_bin) return;
        move(s, k);
        float p2 = 0.f;
        int bin = 0;
        for (size_t j = item_[k].lo; j < item_[k].hi; ++j) {
            const size_t i = order_[j];
            const int here = s.bin[i];
            float* p = &s.p[3 * i];
            if (here >= first_bin)
                for (size_t d = 0; d < 3; ++d) p[d] += s.as[3 * i + d] * kick[here];
            p2 = std::max(p2, p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
            bin = std::max(bin, here);
        }
        b.fastest = std::sqrt(double(p2)) * (1. + 1e-6), b.bin = bin;
    });
    way_ += dr;
}

int GpuTree::finish(int first_bin, const std::function<int(const uint32_t*, size_t, size_t)>& f) {
    each_block([&](size_t k) {
        if (block_[k].bin >= first_bin) block_[k].bin = f(order_.data(), item_[k].lo, item_[k].hi);
    });
    int bin = 0;
    for (size_t k = 0; k < item_.size(); ++k)
        if (!item_[k].top && item_[k].hi > item_[k].lo) bin = std::max(bin, block_[k].bin);
    return bin;
}

// The blocks with a particle that wants a force, and those that may have one within rcut of such a block: the boxes, each
// grown by the way its particles can have gone since, so that both their old and their new places are inside.
std::vector<uint32_t> GpuTree::near(int first_bin) const {
    std::vector<uint32_t> with, all;
    size_t particles = 0;
    for (size_t k = 0; k < item_.size(); ++k) {
        if (item_[k].top || item_[k].hi == item_[k].lo) continue;
        all.push_back(uint32_t(k));
        if (block_[k].bin >= first_bin) with.push_back(uint32_t(k)), particles += item_[k].hi - item_[k].lo;
    }
    if (particles > order_.size() / 2) return all;   // (then it is all of them, or nearly)
    std::vector<uint8_t> in(all.size(), 0);
    const auto grown = [&](const Block& b) { return b.fastest * std::abs(way_ - b.at); };
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t q = 0; q < int64_t(all.size()); ++q) {
        const Block& b = block_[all[size_t(q)]];
        if (b.bin >= first_bin) {
            in[size_t(q)] = 1;
            continue;
        }
        for (uint32_t w : with) {
            const Block& a = block_[w];
            const double more = grown(a) + grown(b);
            double d2 = 0.;
            for (int d = 0; d < 3; ++d) {
                double c = a.middle[d] - b.middle[d];
                c = std::max(0., std::abs(c - box_ * std::nearbyint(c / box_)) - a.half[d] - b.half[d] - more);
                d2 += c * c;
            }
            if (d2 > double(constants_.rcut) * constants_.rcut) continue;
            in[size_t(q)] = 1;
            break;
        }
    }
    size_t n = 0;
    for (size_t q = 0; q < all.size(); ++q)
        if (in[q]) all[n++] = all[q];
    all.resize(n);
    return all;
}

// ---------------------------------------------------------------- the tree kept up

size_t GpuTree::renew(TreePm& s, int first_bin, double after) {
    const double t0 = omp_get_wtime();
    const std::vector<uint32_t> here = near(first_bin);
    size_t all = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : all)
    for (int64_t q = 0; q < int64_t(here.size()); ++q) {
        const size_t k = here[size_t(q)];
        move(s, k);
        if (block_[k].bin < first_bin) continue;
        size_t active = 0;
        for (size_t j = item_[k].lo; j < item_[k].hi; ++j) active += s.bin[order_[j]] >= first_bin ? 1 : 0;
        block_[k].since += double(active) / double(item_[k].hi - item_[k].lo);
        all += active;
    }
    moments_due_ = true;
    s.stats.t_move += omp_get_wtime() - t0;
    fresh_ += double(all) / double(order_.size());
    if (fresh_ <= after) return 0;
    fresh_ = 0.;
    std::vector<uint32_t> worn;
    for (size_t k = 0; k < item_.size(); ++k)
        if (!item_[k].top && block_[k].since > kWorn) worn.push_back(uint32_t(k));
    if (worn.empty()) return 0;
    mend(s, worn);
    size_t count = 0;
    for (uint32_t k : worn) count += item_[k].hi - item_[k].lo;
    return count;
}

// The blocks 'worn' built again from the particles they have together: each in the block whose cell it is in now, or, when
// it left them all, still in the one it was in, at the closest place to it.
void GpuTree::mend(TreePm& s, const std::vector<uint32_t>& worn) {
    const size_t blocks = worn.size();
    const double scale = double(1 << kKeyBits) / box_;
    std::vector<size_t> from(blocks + 1, 0), at(blocks + 1, 0);
    for (size_t w = 0; w < blocks; ++w) from[w + 1] = from[w] + (item_[worn[w]].hi - item_[worn[w]].lo);
    if (key_.size() < from.back()) {
        const size_t some = std::min(from.back() + from.back() / 4, order_.size());
        for (auto* v : {&key_, &key2_}) v->resize(some);
        for (auto* v : {&idx_, &idx2_, &to_}) v->resize(some);
    }
    order2_.resize(order_.size()), join2_.resize(join_.size());
    const auto inside = [&](size_t w) { return 3 * (kKeyBits - item_[worn[w]].level); };
    // [block then][block now]: particles, then where they go
    std::vector<uint32_t> moves(blocks * blocks, 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t ww = 0; ww < int64_t(blocks); ++ww) {
        const size_t w = size_t(ww);
        const Item& it = item_[worn[w]];
        const Block& b = block_[worn[w]];
        if (it.lo < it.hi) move(s, worn[w]);
        for (size_t j = it.lo, q = from[w]; j < it.hi; ++j, ++q) {
            const uint32_t i = order_[j];
            uint32_t c[3];
            for (size_t d = 0; d < 3; ++d) {
                double v = s.x[3 * size_t(i) + d];
                v -= box_ * std::floor(v / box_);
                c[d] = v < box_ ? cell_of(v, scale) : 0;
            }
            uint64_t key = key_of(c);
            size_t t = w;
            if ((key ^ b.cell) >> inside(w)) {
                size_t lo = 0, hi = blocks;   // the last block whose cell begins at or before it
                while (hi - lo > 1) {
                    const size_t mid = (lo + hi) / 2;
                    if (block_[worn[mid]].cell <= key) lo = mid;
                    else hi = mid;
                }
                if (!((key ^ block_[worn[lo]].cell) >> inside(lo))) {
                    t = lo;
                } else {
                    const int32_t half = int32_t((1u << (kKeyBits - it.level)) / 2), box = 1 << kKeyBits;
                    for (size_t d = 0; d < 3; ++d) {
                        const int32_t middle = int32_t(b.corner[d]) + half;
                        int32_t away = int32_t(c[d]) - middle;
                        away = away < -box / 2 ? away + box : away >= box / 2 ? away - box : away;
                        c[d] = uint32_t(middle + std::clamp(away, -half, std::max(half - 1, 0)));
                    }
                    key = key_of(c);
                }
            }
            key2_[q] = key, idx2_[q] = i, to_[q] = uint32_t(t);
            ++moves[w * blocks + t];
        }
    }
    for (size_t t = 0, sum = 0; t < blocks; ++t) {
        for (size_t w = 0; w < blocks; ++w) {
            const size_t here = moves[w * blocks + t];
            moves[w * blocks + t] = uint32_t(sum);
            sum += here;
        }
        at[t + 1] = sum;
    }
#pragma omp parallel
    {
#pragma omp for schedule(dynamic, 1)
        for (int64_t w = 0; w < int64_t(blocks); ++w)
            for (size_t q = from[size_t(w)]; q < from[size_t(w) + 1]; ++q) {
                const size_t to = moves[size_t(w) * blocks + to_[q]]++;
                key_[to] = key2_[q], idx_[to] = idx2_[q];
            }
#pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < int64_t(blocks); ++t) {
            const size_t a = at[size_t(t)], count = at[size_t(t) + 1] - a;
            radix_sort(key_.data() + a, idx_.data() + a, key2_.data() + a, idx2_.data() + a, count, inside(size_t(t)), 1);
        }
    }
    // the particles' new places: the other blocks' only shift
    const std::vector<Item> before = item_;
    std::vector<size_t> open;
    uint32_t place = 0;
    for (size_t k = 0, w = 0; k < item_.size(); ++k) {
        while (!open.empty() && item_[open.back()].end == k) item_[open.back()].hi = place, open.pop_back();
        item_[k].lo = place;
        if (item_[k].top) {
            open.push_back(k);
            continue;
        }
        if (w < blocks && worn[w] == k) place += uint32_t(at[w + 1] - at[w]), ++w;
        else place += before[k].hi - before[k].lo;
        item_[k].hi = place;
    }
    for (size_t k : open) item_[k].hi = place;
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t kk = 0; kk < int64_t(item_.size()); ++kk) {
        const size_t k = size_t(kk);
        if (item_[k].top) continue;
        const size_t lo = item_[k].lo, count = item_[k].hi - lo;
        const size_t w = size_t(std::lower_bound(worn.begin(), worn.end(), uint32_t(k)) - worn.begin());
        if (w == blocks || worn[w] != k) {
            std::copy_n(order_.data() + before[k].lo, count, order2_.data() + lo);
            std::copy_n(join_.data() + before[k].lo, count, join2_.data() + lo);
            if (before[k].lo != item_[k].lo) block_[k].placed = false;
            continue;
        }
        const uint64_t* key = key_.data() + at[w];
        std::copy_n(idx_.data() + at[w], count, order2_.data() + lo);
        for (size_t i = 0; i < count; ++i) join2_[lo + i] = uint8_t(i ? shared_levels(key[i], key[i - 1]) : 0);
        make_block(k, key);
    }
    order_.swap(order2_), join_.swap(join2_);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t w = 0; w < int64_t(blocks); ++w) {
        const size_t k = worn[size_t(w)];
        block_[k].at = way_, block_[k].bin = 0;
        if (item_[k].hi > item_[k].lo) look(s, k, 0.);
    }
    settle(s);
}

// What the kernels need of a tree that is new or changed: the softening in its order, and the nodes' numbers. A level
// holds its nodes in the depth-first order, so that siblings, which only their descendants part, are neighbours.
void GpuTree::settle(const TreePm& s) {
    const size_t n = order_.size(), items = item_.size();
    float* soft = room<float>(GravityGpu::kSoftening, n);
    // f(node, depth, whether a leaf) through a subtree's nodes, depth first
    const auto through = [&](size_t k, auto f) {
        const std::vector<Builder::Range>& nodes = block_[k].nodes;
        uint32_t end[kLevels + 1];
        const int root = item_[k].depth;
        int depth = root;
        for (uint32_t i = 0; i < uint32_t(nodes.size()); ++i) {
            while (depth > root && i >= end[depth - 1]) --depth;
            f(nodes[i], size_t(depth));
            if (!nodes[i].leaf) end[depth++] = nodes[i].skip;   // its children come next
        }
    };
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t kk = 0; kk < int64_t(items); ++kk) {
        const size_t k = size_t(kk);
        Block& b = block_[k];
        if (item_[k].top) {
            b.deep = {};
            b.deep[size_t(item_[k].depth)] = item_[k].hi > item_[k].lo ? 1 : 0;
            continue;
        }
        if (b.since == 0.) {   // new
            b.deep = {};
            through(k, [&](const Builder::Range&, size_t d) { ++b.deep[d]; });
        }
        for (size_t j = item_[k].lo; j < item_[k].hi; ++j) soft[j] = s.h[order_[j]];
    }
    std::vector<Counts> begin(items + 1);   // where an item's nodes of a level start
    level_.assign(1, 0);
    for (size_t d = 0; d <= size_t(kLevels); ++d) {
        size_t sum = level_.back();
        for (size_t k = 0; k < items; ++k) begin[k][d] = uint32_t(sum), sum += block_[k].deep[d];
        begin[items][d] = uint32_t(sum);
        if (sum >= size_t(1) << kGravNodeBits) throw std::runtime_error("the tree has too many nodes for it");
        if (sum == level_.back()) break;
        level_.push_back(uint32_t(sum));
    }
    const size_t nodes = level_.back();
    GravNode* out = room<GravNode>(GravityGpu::kNodes, nodes);
    room<GravQuad>(GravityGpu::kQuads, nodes);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t kk = 0; kk < int64_t(items); ++kk) {
        const size_t k = size_t(kk), root = size_t(item_[k].depth);
        if (item_[k].lo == item_[k].hi) continue;
        if (item_[k].top) {   // its children are items
            GravNode& g = out[begin[k][root]];
            g.first = begin[k + 1][root + 1], g.count = 0;
            for (size_t j = k + 1; j < item_[k].end; j = item_[j].end) g.count += item_[j].hi > item_[j].lo ? 1 : 0;
            continue;
        }
        Counts next = begin[k], last{};
        through(k, [&](const Builder::Range& r, size_t d) {
            GravNode& g = out[last[d] = next[d]++];
            g.first = r.leaf ? item_[k].lo + r.first : next[d + 1];
            g.count = r.leaf ? r.count | kGravLeaf : 0;
            if (d > root) ++out[last[d - 1]].count;
        });
    }
}

void GpuTree::moments(const TreePm& s) {
    if (!moments_due_) return;
    each_block([&](size_t k) {
        if (block_[k].placed) return;
        for (size_t j = item_[k].lo; j < item_[k].hi; ++j) place_[j] = seen(&s.x[3 * size_t(order_[j])], s.m[order_[j]]);
        block_[k].placed = true;
    });
    gpu_->moments(constants_, level_);
    moments_due_ = false;
}

// The particles of bin >= first_bin in the tree's order, in groups of up to 32 of one block with few large steps
// between neighbours: a group ends where, of its last particles, two neighbours share the fewest cells.
void GpuTree::begin_forces(const TreePm& s, int first_bin) {
    std::vector<uint32_t> with;
    for (size_t k = 0; k < item_.size(); ++k)
        if (!item_[k].top && item_[k].hi > item_[k].lo && block_[k].bin >= first_bin) with.push_back(uint32_t(k));
    std::vector<size_t> t_at(with.size() + 1, 0), g_at(with.size() + 1, 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t w = 0; w < int64_t(with.size()); ++w) {
        const Item& it = item_[with[size_t(w)]];
        size_t c = 0;
        for (size_t j = it.lo; j < it.hi; ++j) c += s.bin[order_[j]] >= first_bin ? 1 : 0;
        t_at[size_t(w) + 1] = c;
    }
    std::partial_sum(t_at.begin(), t_at.end(), t_at.begin());
    targets_ = t_at.back();
    GravTarget* out = room<GravTarget>(GravityGpu::kTargets, targets_);
    std::vector<std::vector<uint32_t>> ends(with.size());
#pragma omp parallel
    {
        std::vector<uint8_t> join;
#pragma omp for schedule(dynamic, 1)
        for (int64_t w = 0; w < int64_t(with.size()); ++w) {
            const Item& it = item_[with[size_t(w)]];
            const size_t first = t_at[size_t(w)], count = t_at[size_t(w) + 1] - first;
            join.clear();
            uint8_t least = 255;   // the levels shared all the way since the last one
            for (size_t j = it.lo, t = first; j < it.hi; ++j) {
                least = std::min(least, join_[j]);
                const size_t i = order_[j];
                if (s.bin[i] < first_bin) continue;
                double a2 = 0.;
                for (size_t c = 3 * i; c < 3 * i + 3; ++c) {
                    const double a = double(s.as[c]) + s.al[c];
                    a2 += a * a;
                }
                out[t++] = {uint32_t(j), float(std::sqrt(a2))};
                join.push_back(least);
                least = 255;
            }
            std::vector<uint32_t>& e = ends[size_t(w)];
            for (size_t lo = 0; lo < count;) {
                size_t cut = std::min(lo + kGravLanes, count);
                const bool last = cut == count;
                int best = last ? 1 : 255;   // (two particles of different quarters of the box never share a group)
                for (size_t j = cut; j > lo; --j) {
                    if (j < count && ((!last && j >= lo + kFewest && join[j] < best) || join[j] < 2)) cut = j, best = join[j];
                }
                e.push_back(uint32_t(first + cut));
                lo = cut;
            }
            g_at[size_t(w) + 1] = e.size();
        }
    }
    std::partial_sum(g_at.begin(), g_at.end(), g_at.begin());
    groups_ = g_at.back();
    if (!groups_) return;
    uint32_t* group = room<uint32_t>(GravityGpu::kGroups, groups_ + 1);
    group[0] = 0;
#pragma omp parallel for schedule(static)
    for (int64_t w = 0; w < int64_t(with.size()); ++w) std::copy(ends[size_t(w)].begin(), ends[size_t(w)].end(), group + 1 + g_at[size_t(w)]);
    room<GravForce>(GravityGpu::kForces, targets_);
    room<GravCount>(GravityGpu::kCounts, groups_);
    gpu_->forces(constants_, uint32_t(groups_));
}

void GpuTree::end_forces(TreePm& s) {
    gpu_->wait();
    if (!groups_) return;
    const GravTarget* t = room<GravTarget>(GravityGpu::kTargets, targets_);
    const GravForce* f = room<GravForce>(GravityGpu::kForces, targets_);
#pragma omp parallel for schedule(guided, kShare)
    for (int64_t k = 0; k < int64_t(targets_); ++k)
        for (size_t d = 0; d < 3; ++d) s.as[3 * size_t(order_[t[k].i]) + d] = f[k].g[d];
    const uint32_t* group = room<uint32_t>(GravityGpu::kGroups, groups_ + 1);
    const GravCount* c = room<GravCount>(GravityGpu::kCounts, groups_);
    double pp = 0., pc = 0., opened = 0., steps = 0.;
#pragma omp parallel for schedule(guided, kShare) reduction(+ : pp, pc, opened, steps)
    for (int64_t k = 0; k < int64_t(groups_); ++k) {
        const double here = group[k + 1] - group[k];
        pp += here * c[k].pp, pc += here * c[k].pc, opened += c[k].opened, steps += c[k].steps;
    }
    s.stats.targets += double(targets_), s.stats.pp += pp, s.stats.pc += pc, s.stats.opened += opened;
    s.stats.groups += double(groups_), s.stats.steps += steps;
}

}  // namespace lamina
