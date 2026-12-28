#include "caustic_skeleton.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

#include <omp.h>
#include <unistd.h>

#include "expansion.h"
#include "explore_flow.h"
#include "free_later.h"
#include "explore_zoom.h"
#include "grid.h"
#include "h5util.h"
#include "ndfilter.h"
#include "particle_rows.h"
#include "pointstack.h"
#include "smooth3d.h"
#include "spectral.h"
#include "table_io.h"
#include "../gb_units.h"
#include "util.h"

namespace lamina::explore::skel {

namespace fs = std::filesystem;
using vol::Progress;

namespace {
constexpr int64_t kChunk = int64_t(1) << 22;            // particles read at once
constexpr int kVersion = 3;                             // of the file and the method: kept files of another are made again

// there is no skeleton of these files at this smoothing, now or later
struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void stage(Progress* p, const char* what, int64_t total) {
    if (!p) return;
    p->set_stage(what);
    p->done = 0, p->total = total;
}
void check(Progress* p) {
    if (p && p->cancel.load()) throw vol::Cancelled();
}
std::string file_name(const std::string& p) { return fs::path(p).filename().generic_string(); }
double wrap1(double f) {
    f -= std::floor(f);
    return f < 1.0 ? f : 0.0;
}

// ---- a snapshot's or the initial conditions' dark matter, a chunk of rows at a time
struct Particles {
    std::string path;
    h5::Id file, pos, ids;
    std::optional<flow::RawColumn> raw_pos, raw_ids;
    int64_t n = 0;
    double box = 0;                                     // in the unit of the file's own coordinates
    explicit Particles(const std::string& p) : path(p) {
        h5::quiet();
        file = h5::open_file(p);
        for (const char* d : {"PartType1/Coordinates", "PartType1/ParticleIDs"})
            if (!h5::exists(file, d)) throw std::runtime_error(file_name(p) + " has no " + d);
        pos = h5::open_dataset(file, "PartType1/Coordinates");
        ids = h5::open_dataset(file, "PartType1/ParticleIDs");
        n = int64_t(h5::shape_of(ids).rows());
        const auto sh = h5::shape_of(pos);
        if (sh.dims.size() != 2 || sh.dims[1] != 3 || int64_t(sh.dims[0]) != n || n < 1)
            throw std::runtime_error(file_name(p) + ": not one position per dark matter particle");
        box = header_value(p, "BoxSize").value_or(0.0);
        if (!(box > 0)) throw std::runtime_error(file_name(p) + " has no box size");
        raw_pos = flow::RawColumn::of(pos, p, false);
        raw_ids = flow::RawColumn::of(ids, p, true);
    }
    void read(int64_t r0, int64_t m, std::vector<uint64_t>& id) const {
        id.resize(size_t(m));
        if (raw_ids) {
            raw_ids->read(r0, m, id.data());
        } else {
            const h5::Gate gate;
            h5::read_rows(ids, hsize_t(r0), hsize_t(m), H5T_NATIVE_UINT64, id.data());
        }
    }
    void read(int64_t r0, int64_t m, std::vector<double>& x) const {
        x.resize(size_t(3 * m));
        if (raw_pos) {
            raw_pos->read(r0, m, x.data());
        } else {
            const h5::Gate gate;
            h5::read_rows(pos, hsize_t(r0), hsize_t(m), H5T_NATIVE_DOUBLE, x.data());
        }
    }
};

// fn(first, last) over [0, n) in pieces, side by side
template <class F>
void pieces(int64_t n, Progress* p, const F& fn) {
    constexpr int64_t kPiece = int64_t(1) << 16;
    vol::parallel_for((n + kPiece - 1) / kPiece, [&](int64_t i) { fn(i * kPiece, std::min(n, (i + 1) * kPiece)); }, p);
}

// ---- each particle's place in the initial conditions, looked up by its ID: 6 bytes an ID, as fractions of the box in
// steps of 1/65535 (0: no such ID)
class StartPlaces {
public:
    StartPlaces(const Particles& ic, Progress* p) {
        std::vector<uint64_t> id;
        uint64_t most = 0;
        for (int64_t r = 0; r < ic.n; r += kChunk) {
            check(p);
            ic.read(r, std::min(kChunk, ic.n - r), id);
            const uint64_t lo = *std::min_element(id.begin(), id.end()), hi = *std::max_element(id.begin(), id.end());
            first_ = r == 0 ? lo : std::min(first_, lo);
            most = std::max(most, hi);
            if (p) p->done = std::min(ic.n, r + kChunk) / 4;
        }
        const uint64_t span = most - first_ + 1;
        direct_ = span <= uint64_t(4) * uint64_t(ic.n) + 1024;
        slots_ = direct_ ? int64_t(span) : ic.n;
        // (more than 'bytes' where the IDs have gaps)
        if (const double free = available_memory_bytes(), needs = bytes(slots_) + (direct_ ? 0 : 16.0 * double(ic.n)); free > 0 && needs > free)
            throw std::runtime_error("needs " + gb::memory(needs) + " of memory, " + gb::memory(free) + " free");
        if (!direct_) id_.resize(size_t(ic.n));
        large_zeros(q_, 3 * slots_);
    }
    static double bytes(int64_t n) { return 6.0 * double(n); }
    void put(int64_t row, uint64_t id, const double f[3]) {
        const int64_t at = direct_ ? int64_t(id - first_) : row;
        if (!direct_) id_[size_t(row)] = {id, uint32_t(row)};
        for (int k = 0; k < 3; k++) q_[size_t(3 * at + k)] = uint16_t(1 + std::min(65534, int(f[k] * 65535.0)));
    }
    void done() {
        if (!direct_) std::sort(id_.begin(), id_.end());
    }
    bool find(uint64_t id, double f[3]) const {
        int64_t at;
        if (direct_) {
            if (id < first_ || id - first_ >= uint64_t(slots_)) return false;
            at = int64_t(id - first_);
        } else {
            const auto it = std::lower_bound(id_.begin(), id_.end(), std::pair<uint64_t, uint32_t>{id, 0});
            if (it == id_.end() || it->first != id) return false;
            at = it->second;
        }
        const uint16_t* q = &q_[size_t(3 * at)];
        if (!q[0]) return false;
        for (int k = 0; k < 3; k++) f[k] = (q[k] - 0.5) / 65535.0;
        return true;
    }

private:
    uint64_t first_ = 0;
    bool direct_ = true;
    int64_t slots_ = 0;
    std::vector<uint16_t> q_;
    std::vector<std::pair<uint64_t, uint32_t>> id_;
};

// ---- particles put on a periodic mesh, each on the 'width' planes from floor(u) + 'below' on: the planes in blocks, every
// other block at a time, each block's particles in the file's order, so that the sums do not depend on the threads
template <class Put>
void by_blocks(int64_t m, int n, const std::vector<int32_t>& plane, const Put& put, Progress* p) {
    const int blocks = std::max(1, n / 4 / 2 * 2);      // (4 planes or more: two blocks of one turn never meet)
    auto block_of = [&](int32_t i) { return int(int64_t(i) * blocks / n); };
    // (the block's first plane is ceil(b n / blocks): blocks of n / blocks or one more planes)
    std::vector<int64_t> at(size_t(blocks) + 1, 0);
    for (int64_t r = 0; r < m; r++)
        if (plane[size_t(r)] >= 0) at[size_t(block_of(plane[size_t(r)])) + 1]++;
    std::partial_sum(at.begin(), at.end(), at.begin());
    std::vector<int64_t> next(at.begin(), at.end() - 1);
    std::vector<int32_t> order(size_t(at.back()));
    for (int64_t r = 0; r < m; r++)
        if (plane[size_t(r)] >= 0) order[size_t(next[size_t(block_of(plane[size_t(r)]))]++)] = int32_t(r);
    for (int turn = 0; turn < 2; turn++)
        vol::parallel_for((blocks + 1 - turn) / 2, [&](int64_t j) {
            const size_t b = size_t(2 * j + turn);
            for (int64_t i = at[b]; i < at[b + 1]; i++) put(order[size_t(i)]);
        }, p);
}

// ---- the largest eigenvalue of a symmetric matrix (xx xy xz yy yz zz), the gap to the second one, and its direction
void largest(const double m[6], double& l1, double& gap, double v[3]) {
    const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5];
    const double q = (a + d + f) / 3, off = b * b + c * c + e * e;
    const double p = std::sqrt(((a - q) * (a - q) + (d - q) * (d - q) + (f - q) * (f - q) + 2 * off) / 6);
    if (p < 1e-30) {
        l1 = q, gap = 0, v[0] = 1, v[1] = v[2] = 0;
        return;
    }
    const double B[6] = {(a - q) / p, b / p, c / p, (d - q) / p, e / p, (f - q) / p};
    const double r = 0.5 * (B[0] * (B[3] * B[5] - B[4] * B[4]) - B[1] * (B[1] * B[5] - B[4] * B[2]) +
                            B[2] * (B[1] * B[4] - B[3] * B[2]));
    const double t = std::acos(std::clamp(r, -1.0, 1.0)) / 3;
    l1 = q + 2 * p * std::cos(t);
    const double l3 = q + 2 * p * std::cos(t + 2 * M_PI / 3), l2 = 3 * q - l1 - l3;
    gap = std::max(0.0, l1 - l2);
    const double R[3][3] = {{a - l1, b, c}, {b, d - l1, e}, {c, e, f - l1}};
    double best = 0;
    v[0] = 1, v[1] = v[2] = 0;
    for (int i = 0; i < 3; i++) {
        const double *x = R[i], *y = R[(i + 1) % 3];
        const double u[3] = {x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]};
        const double s = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        if (s <= best) continue;
        best = s;
        const double w = 1 / std::sqrt(s);
        for (int k = 0; k < 3; k++) v[k] = u[k] * w;
    }
}

// a corner while the walls are cut: its place in nodes, l1 and the second derivative along v1
struct Corner {
    double x[3], l1, h;
};
constexpr int kSteps = 2048;                            // corners nearer than 1/2048 node are one
uint64_t key_of(const double x[3], int n) {
    uint64_t k = 0;
    for (int a = 0; a < 3; a++) {
        const int64_t span = int64_t(n) * kSteps;
        int64_t i = std::llround(x[a] * kSteps) % span;
        if (i < 0) i += span;
        k = k << 21 | uint64_t(i);
    }
    return k;
}
// the point of the edge a - b where 'f' (its values there) is 0; the same bits whichever end comes first
Corner cut(const Corner& a, const Corner& b, double fa, double fb, int n) {
    if (key_of(a.x, n) > key_of(b.x, n)) return cut(b, a, fb, fa, n);
    const double w = fa / (fa - fb);
    Corner c;
    for (int k = 0; k < 3; k++) c.x[k] = a.x[k] + w * (b.x[k] - a.x[k]);
    c.l1 = a.l1 + w * (b.l1 - a.l1), c.h = a.h + w * (b.h - a.h);
    return c;
}

// one layer of cells' share of the walls and lines, its corners each once
struct Layer {
    std::vector<double> x;
    std::vector<float> l1;
    std::vector<uint32_t> tri;
    std::vector<double> swallowtail, umbilic;
    std::unordered_map<uint64_t, uint32_t> at;          // corner -> its number here
    uint32_t number(const Corner& c, int n) {
        const auto [it, fresh] = at.try_emplace(key_of(c.x, n), uint32_t(l1.size()));
        if (fresh) x.insert(x.end(), c.x, c.x + 3), l1.push_back(float(c.l1));
        return it->second;
    }
};
}  // namespace

int64_t Skeleton::bytes() const {
    return int64_t(x.size() * 4 + normal.size() + l1.size() * 4 + tri.size() * 4 + (swallowtail.size() + umbilic.size()) * 4);
}

Sheets sheets(std::array<std::vector<float>, 6>& H, int n, Progress* progress, int64_t most) {
    const int64_t nn = int64_t(n) * n;
    for (const auto& c : H)
        if (int64_t(c.size()) != nn * n) throw std::invalid_argument("sheets: the second derivatives are not n^3 each");
    // in place: H becomes l1, l1 - l2, v1 (3) and g = v1 . grad l1
    // ('gap' below 0: v1 turns by more than 45 degrees to a node beside it, as around a line where l1 = l2)
    std::vector<float>&l1 = H[0], &gap = H[1], &g = H[5];
    std::array<const std::vector<float>*, 3> V{&H[2], &H[3], &H[4]};
    stage(progress, "finding the walls", 5 * n);
    vol::parallel_for(n, [&](int64_t a) {
        for (int64_t i = a * nn; i < (a + 1) * nn; i++) {
            double m[6], w, dw, v[3];
            for (size_t k = 0; k < 6; k++) m[k] = H[k][size_t(i)];
            largest(m, w, dw, v);
            H[0][size_t(i)] = float(w), H[1][size_t(i)] = float(dw);
            for (size_t k = 0; k < 3; k++) H[2 + k][size_t(i)] = float(v[k]);
        }
    }, progress, true);
    auto id = [&](int64_t a, int64_t b, int64_t c) {
        auto w = [&](int64_t i) { return i < 0 ? i + n : i >= n ? i - n : i; };
        return size_t((w(a) * n + w(b)) * n + w(c));
    };
    auto along = [&](size_t i, size_t j) {              // v1(i) . v1(j)
        return (*V[0])[i] * (*V[0])[j] + (*V[1])[i] * (*V[1])[j] + (*V[2])[i] * (*V[2])[j];
    };
    // v1 . grad of 'f' at each node; a value's sign follows v1's (even: it does not)
    auto slope = [&](const std::vector<float>& f, bool even, std::vector<float>& out) {
        vol::parallel_for(n, [&](int64_t a) {
            for (int64_t b = 0; b < n; b++)
                for (int64_t c = 0; c < n; c++) {
                    const size_t i = id(a, b, c);
                    auto F = [&](size_t j) { return even || along(i, j) >= 0 ? f[j] : -f[j]; };
                    out[i] = 0.5f * ((F(id(a + 1, b, c)) - F(id(a - 1, b, c))) * (*V[0])[i] +
                                     (F(id(a, b + 1, c)) - F(id(a, b - 1, c))) * (*V[1])[i] +
                                     (F(id(a, b, c + 1)) - F(id(a, b, c - 1))) * (*V[2])[i]);
                }
        }, progress, true);
    };
    slope(l1, true, g);
    vol::parallel_for(n, [&](int64_t a) {
        for (int64_t b = 0; b < n; b++)
            for (int64_t c = 0; c < n; c++) {
                const size_t i = id(a, b, c);
                for (const size_t j : {id(a + 1, b, c), id(a - 1, b, c), id(a, b + 1, c), id(a, b - 1, c), id(a, b, c + 1), id(a, b, c - 1)})
                    if (const float w = along(i, j); w * w < 0.5f) {
                        gap[i] = -gap[i] - 1e-20f;
                        break;
                    }
            }
    }, progress, true);
    // the walls' edges are swallowtail lines only where the slopes there do not reach across such a turn
    auto smooth_around = [&](int64_t a, int64_t b, int64_t c) {
        for (int64_t i = a - 1; i <= a + 2; i++)
            for (int64_t j = b - 1; j <= b + 2; j++)
                for (int64_t k = c - 1; k <= c + 2; k++)
                    if (gap[id(i, j, k)] < 0) return false;
        return true;
    };
    std::vector<float> h;
    large_zeros(h, nn * n);
    slope(g, false, h);

    // cell by cell: marching tetrahedra on g = 0, the pieces kept where h < 0 and l1 >= 1
    static constexpr int kTets[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7}, {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
    static constexpr int kFaces[6][4] = {{0, 1, 3, 2}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 3, 7, 5}};
    std::vector<Layer> layers(static_cast<size_t>(n));
    std::atomic<int64_t> made_so_far{0};
    vol::parallel_for(n, [&](int64_t a) {
        if (made_so_far > most) return;
        Layer& L = layers[size_t(a)];
        std::vector<Corner> poly, half;
        std::vector<char> made;
        for (int64_t b = 0; b < n; b++)
            for (int64_t c = 0; c < n; c++) {
                size_t q[8];
                float top = -1e30f;
                for (int k = 0; k < 8; k++) q[k] = id(a + (k >> 2 & 1), b + (k >> 1 & 1), c + (k & 1)), top = std::max(top, l1[q[k]]);
                if (top < 1.0f) continue;
                const double base[3] = {double(a), double(b), double(c)};
                // l1 = l2 passes through a face around which v1 comes back turned over: between two such faces, a line
                double hit[6][3];
                int hits = 0;
                for (const auto& f : kFaces) {
                    int sign = 1;
                    for (int k = 0; k < 4; k++)
                        if (along(q[f[k]], q[f[(k + 1) % 4]]) < 0) sign = -sign;
                    if (sign > 0) continue;
                    double p[3] = {0, 0, 0}, W = 0;
                    for (int z : f) {
                        const double w = 1 / (double(gap[q[z]]) * gap[q[z]] + 1e-6);
                        W += w, p[0] += w * (z >> 2 & 1), p[1] += w * (z >> 1 & 1), p[2] += w * (z & 1);
                    }
                    for (int k = 0; k < 3; k++) hit[hits][k] = base[k] + p[k] / W;
                    hits++;
                }
                if (hits == 2)
                    for (int e = 0; e < 2; e++) L.umbilic.insert(L.umbilic.end(), hit[e], hit[e] + 3);
                if (hits) continue;                     // (v1 has no one direction in this cell)
                Corner N[8];
                double G[8];
                for (int k = 0; k < 8; k++) {
                    N[k] = {{base[0] + (k >> 2 & 1), base[1] + (k >> 1 & 1), base[2] + (k & 1)}, l1[q[k]], h[q[k]]};
                    G[k] = along(q[0], q[k]) < 0 ? -double(g[q[k]]) : double(g[q[k]]);
                }
                for (const auto& T : kTets) {
                    int in[4], out[4], ni = 0, no = 0;
                    for (int k : T) (G[k] > 0 ? in[ni++] : out[no++]) = k;
                    if (!ni || !no) continue;
                    // (the corner on the edge between two nodes, from the lower one: the same bits in every cell there)
                    auto on = [&](int i, int j) {
                        if (i > j) std::swap(i, j);
                        const double w = G[i] / (G[i] - G[j]);
                        Corner r;
                        for (int k = 0; k < 3; k++) r.x[k] = N[i].x[k] + w * (N[j].x[k] - N[i].x[k]);
                        r.l1 = N[i].l1 + w * (N[j].l1 - N[i].l1), r.h = N[i].h + w * (N[j].h - N[i].h);
                        return r;
                    };
                    Corner P[4];
                    int m = 0;
                    if (ni == 1) for (int k = 0; k < 3; k++) P[m++] = on(in[0], out[k]);
                    else if (no == 1) for (int k = 0; k < 3; k++) P[m++] = on(in[k], out[0]);
                    else P[0] = on(in[0], out[0]), P[1] = on(in[0], out[1]), P[2] = on(in[1], out[1]), P[3] = on(in[1], out[0]), m = 4;
                    for (int t = 0; t + 2 < m; t++) {
                        poly.assign({P[0], P[t + 1], P[t + 2]});
                        half.clear(), made.clear();
                        for (size_t k = 0; k < poly.size(); k++) {
                            const Corner &x = poly[k], &y = poly[(k + 1) % poly.size()];
                            if (x.h < 0) half.push_back(x), made.push_back(0);
                            if ((x.h < 0) != (y.h < 0)) half.push_back(cut(x, y, x.h, y.h, n)), made.push_back(1);
                        }
                        if (half.size() < 3) continue;
                        const Corner* e[2];
                        int ne = 0;
                        for (size_t k = 0; k < half.size(); k++)
                            if (made[k] && ne < 2) e[ne++] = &half[k];
                        if (ne == 2 && e[0]->l1 >= 1 && e[1]->l1 >= 1 && smooth_around(a, b, c))
                            for (const Corner* z : e) L.swallowtail.insert(L.swallowtail.end(), z->x, z->x + 3);
                        poly.clear();
                        for (size_t k = 0; k < half.size(); k++) {
                            const Corner &x = half[k], &y = half[(k + 1) % half.size()];
                            if (x.l1 >= 1) poly.push_back(x);
                            if ((x.l1 >= 1) != (y.l1 >= 1)) poly.push_back(cut(x, y, x.l1 - 1, y.l1 - 1, n)), poly.back().l1 = 1;
                        }
                        for (size_t k = 1; k + 1 < poly.size(); k++) {
                            const uint32_t i0 = L.number(poly[0], n), i1 = L.number(poly[k], n), i2 = L.number(poly[k + 1], n);
                            if (i0 != i1 && i1 != i2 && i2 != i0) L.tri.insert(L.tri.end(), {i0, i1, i2});
                        }
                    }
                }
            }
        made_so_far += int64_t(L.tri.size() / 3);
    }, progress, true);
    if (made_so_far > most) throw Refused("too many walls to draw: smooth more");
    std::vector<float>().swap(h);

    // the layers put together: a corner on the plane between two layers is the later one's
    Sheets S;
    S.n = n;
    std::vector<std::vector<int64_t>> global(static_cast<size_t>(n));   // >= 0: its own number, < 0: -1 - the later layer's
    std::vector<int64_t> first(size_t(n) + 1, 0);
    vol::parallel_for(n, [&](int64_t a) {
        const Layer &L = layers[size_t(a)], &next = layers[size_t((a + 1) % n)];
        auto& G = global[size_t(a)];
        G.assign(L.l1.size(), 0);
        for (const auto& [key, i] : L.at) {
            const int64_t plane = int64_t(key >> 42);
            if (plane != (a + 1) % n * kSteps) continue;
            if (const auto it = next.at.find(key); it != next.at.end()) G[i] = -1 - int64_t(it->second);
        }
        int64_t own = 0;
        for (auto& v : G)
            if (v >= 0) v = own++;
        first[size_t(a) + 1] = own;
    }, progress);
    std::partial_sum(first.begin(), first.end(), first.begin());
    if (first.back() >= int64_t(UINT32_MAX)) throw Refused("too many walls to draw: smooth more");
    auto number = [&](int64_t a, uint32_t i) {
        for (;;) {                                      // (a corner may lie on two planes' corner of the box: at most twice)
            const int64_t v = global[size_t(a)][i];
            if (v >= 0) return uint32_t(first[size_t(a)] + v);
            i = uint32_t(-1 - v), a = (a + 1) % n;
        }
    };
    S.x.resize(size_t(3 * first.back())), S.l1.resize(size_t(first.back()));
    std::vector<int64_t> t0(size_t(n) + 1, 0);
    for (int a = 0; a < n; a++) t0[size_t(a) + 1] = t0[size_t(a)] + int64_t(layers[size_t(a)].tri.size());
    S.tri.resize(size_t(t0.back()));
    vol::parallel_for(n, [&](int64_t a) {
        const Layer& L = layers[size_t(a)];
        for (size_t i = 0; i < L.l1.size(); i++) {
            if (global[size_t(a)][i] < 0) continue;
            const uint32_t j = number(a, uint32_t(i));
            S.l1[j] = L.l1[i];
            for (size_t k = 0; k < 3; k++) S.x[3 * size_t(j) + k] = L.x[3 * i + k] >= n ? L.x[3 * i + k] - n : L.x[3 * i + k];
        }
        for (size_t i = 0; i < L.tri.size(); i++) S.tri[size_t(t0[size_t(a)]) + i] = number(a, L.tri[i]);
    }, progress);
    for (const Layer& L : layers) {
        S.swallowtail.insert(S.swallowtail.end(), L.swallowtail.begin(), L.swallowtail.end());
        S.umbilic.insert(S.umbilic.end(), L.umbilic.begin(), L.umbilic.end());
    }
    return S;
}

// ---------------------------------------------------------------------------------------------- the whole calculation
std::optional<Inputs> inputs_of(const std::string& snapshot, const std::string& ics, double box, std::string* why,
                                std::optional<double> redshift) {
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return std::nullopt;
    };
    if (snapshot.empty() || !file_stamp(snapshot).ok()) return no("needs the snapshot");
    if (ics.empty() || !file_stamp(ics).ok()) return no("needs the initial conditions");
    if (!(box > 0)) return no("needs the box's size");
    Inputs in;
    in.snapshot = snapshot, in.ics = ics, in.box = box;
    auto scale = [](const std::string& f) -> std::optional<double> {
        if (const auto a = header_value(f, "Time"); a && *a > 0) return a;
        if (const auto z = header_value(f, "Redshift"); z && *z > -1) return 1 / (1 + *z);
        return std::nullopt;
    };
    const auto a0 = scale(ics), a1 = redshift && *redshift > -1 ? std::optional<double>(1 / (1 + *redshift)) : scale(snapshot);
    if (!a0 || !a1) return no("needs the redshifts in the files' headers");
    if (*a0 > 0.5 * *a1) return no("needs initial conditions from long before the snapshot");
    flow::Cosmology c;                                  // the header's, else IllustrisTNG's (flow::cosmology)
    if (const auto om = header_value(snapshot, "Omega0"); om && *om > 0 && *om <= 1.5) {
        c.Om = *om, c.OL = header_value(snapshot, "OmegaLambda").value_or(1.0 - *om);
        if (const auto w0 = header_value(snapshot, "DarkEnergyW0")) c.de = {*w0, header_value(snapshot, "DarkEnergyWa").value_or(0.0)};
    }
    in.growth = growth_d(*a1, c.Om, c.OL, c.de) / growth_d(*a0, c.Om, c.OL, c.de);
    in.a = *a1, in.om = c.Om, in.ol = c.OL, in.de = c.de;
    // (remembered per file: the app asks on every change, also while another thread is reading with HDF5)
    auto rows = [](const std::string& file) {
        try {
            return int64_t(remembered_value(file, "dark-matter-with-ids", [file]() -> std::optional<double> {
                h5::quiet();
                const h5::Id f = h5::open_file(file);
                if (!h5::exists(f, "PartType1/Coordinates") || !h5::exists(f, "PartType1/ParticleIDs")) return 0.0;
                return double(h5::shape_of(h5::open_dataset(f, "PartType1/ParticleIDs")).rows());
            }).value_or(0.0));
        } catch (const std::exception&) {               // (not readable now: asked again next time)
            return int64_t(0);
        }
    };
    in.particles = rows(ics);
    if (in.particles < 1) return no("needs dark matter with IDs in the initial conditions");
    if (!(in.growth > 0) || !std::isfinite(in.growth)) return no("needs the redshifts in the files' headers");
    const int64_t there = rows(snapshot);
    if (there < 1) return no("needs dark matter with IDs in the snapshot");
    if (double(there) < 0.8 * double(in.particles)) return no("needs the whole snapshot in one file");
    if (0.9 * double(there) > double(in.particles)) return no("needs the whole initial conditions in one file");
    return in;
}

namespace {
std::optional<Inputs> look_for_inputs(const OutputSet& out, const std::string& ics, const std::vector<std::string>& ic_roots,
                                      std::string* why) {
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return std::nullopt;
    };
    const OutputSet& o = out.parent ? *out.parent : out;
    if (!ics.empty() && !file_stamp(ics).ok()) return no("the initial conditions chosen are not there");
    if (o.dim != 3) return no("needs a 3D output");
    if (!o.box || !o.wraps()) return no("needs a whole periodic box");
    const auto L = o.length();
    if (!(L[0] > 0) || std::fabs(L[1] - L[0]) > 1e-6 * L[0] || std::fabs(L[2] - L[0]) > 1e-6 * L[0]) return no("needs a cubic box");
    const auto from = server_settings(o, "", ics, ic_roots);
    const std::string snapshot = from ? from->snapshot : o.snapshot_file().value_or("");
    if (snapshot.empty()) return no("needs the snapshot");
    // (standard DTFE's grids name no initial conditions: those beside the simulation do)
    return inputs_of(snapshot,
                     from && !from->lagrangian_input.empty() ? from->lagrangian_input
                     : !ics.empty()                          ? ics
                                    : find_ics(fs::path(snapshot).parent_path().parent_path().generic_string(), ic_roots),
                     L[0], why, o.redshift);
}
}  // namespace

std::optional<Inputs> inputs(const OutputSet& out, const std::string& ics, const std::vector<std::string>& ic_roots,
                             std::string* why) {
    const OutputSet& o = out.parent ? *out.parent : out;
    std::string question = "skeleton|" + o.root + "|" + std::to_string(o.n) + "|" + std::to_string(o.dim) + "|" + ics;
    for (const auto& r : ic_roots) question += "|" + r;
    using Answer = std::pair<std::optional<Inputs>, std::string>;
    const Answer a = last_answer<Answer>(question, [&] {
        Answer x;
        x.first = look_for_inputs(out, ics, ic_roots, &x.second);
        return x;
    }, {});
    if (why && !a.first) *why = a.second;
    return a.first;
}

FoldTimes::FoldTimes(const Inputs& in) {
    constexpr int kSteps = 600;                         // (over three decades of a: redshifts to a few 1e-5)
    const double now = growth_d(in.a, in.om, in.ol, in.de), low = std::log(1e-3);
    for (int i = 0; i <= kSteps; i++) {
        const double x = std::log(in.a) + low * (1 - double(i) / kSteps);
        x_.push_back(x), d_.push_back(i == kSteps ? 0.0 : std::log(growth_d(std::exp(x), in.om, in.ol, in.de) / now));
    }
}

namespace {
double between(const std::vector<double>& x, const std::vector<double>& y, double at) {
    const size_t j = size_t(std::clamp<int64_t>(std::upper_bound(x.begin(), x.end(), at) - x.begin(), 1, int64_t(x.size()) - 1));
    const double w = std::clamp((at - x[j - 1]) / (x[j] - x[j - 1]), 0.0, 1.0);
    return y[j - 1] + w * (y[j] - y[j - 1]);
}
}  // namespace

double FoldTimes::redshift(double l1) const { return std::exp(-between(d_, x_, -std::log(std::max(1.0, l1)))) - 1; }
double FoldTimes::l1(double redshift) const { return std::exp(-between(x_, d_, -std::log(1 + redshift))); }

double least_smoothing(const Inputs& in) {
    const double apart = in.box / std::cbrt(double(std::max<int64_t>(1, in.particles)));
    return std::max(1.5 * apart, in.box * kNodesPerLength / kMostNodes);
}

double default_smoothing(const Inputs& in) {
    const double s = 3.0 * std::sqrt(in.box / 110.0), least = least_smoothing(in);
    return std::max(std::max(0.5, std::round(2 * s) / 2), std::ceil(10 * least) / 10);
}

int nodes_for(double box, double smoothing) {
    const double want = std::max(16.0, box / smoothing * kNodesPerLength);
    for (int n = 16; n <= kMostNodes; n += 2) {         // the first even product of 2, 3 and 5 that is enough
        if (n < want - 1e-6) continue;
        int m = n;
        for (int f : {2, 3, 5})
            while (m % f == 0) m /= f;
        if (m == 1) return n;
    }
    return kMostNodes;
}

double need_bytes(const Inputs& in, double smoothing) {
    const double n = nodes_for(in.box, smoothing);      // (the transforms: 5 grids of double and float, 8 of 24 bytes)
    return StartPlaces::bytes(in.particles) + 40.0 * n * n * n + 1e9;
}

namespace {
// the cells of a periodic n^3 mesh of 'stride' values each averaged onto one of m^3 (m <= n)
Grid<float> coarse(const std::vector<float>& f, int n, int m, size_t stride, size_t k) {
    std::vector<double> sum(size_t(m) * size_t(m) * size_t(m), 0.0);
    std::vector<int64_t> count(sum.size(), 0);
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++)
            for (int64_t c = 0; c < n; c++) {
                const size_t to = size_t((a * m / n * m + b * m / n) * m + c * m / n);
                sum[to] += f[size_t((a * n + b) * n + c) * stride + k], count[to]++;
            }
    Grid<float> g;
    g.dim = 3, g.n0 = g.n1 = g.n2 = m;
    g.v.resize(sum.size());
    for (size_t i = 0; i < sum.size(); i++) g.v[i] = float(sum[i] / double(count[i]));
    return g;
}

// how well the matter's convergence since the initial conditions (-div of its displacement, on M^3 nodes of 3 values)
// follows their own density: the correlation over a mesh of 'was' cells, smoothed; near 1 for the run's own, near 0 for
// another run's, whose particles may carry the same IDs
double follows(Grid<float> was, const std::vector<float>& move, int M, double box) {
    const int64_t m = was.n0;
    std::array<Grid<float>, 3> d;
    for (size_t k = 0; k < 3; k++) d[k] = coarse(move, M, int(m), 3, k);
    Grid<float> now = was;
    auto w = [m](int64_t i) { return (i + m) % m; };
    for (int64_t a = 0; a < m; a++)
        for (int64_t b = 0; b < m; b++)
            for (int64_t c = 0; c < m; c++)
                now.v[size_t((a * m + b) * m + c)] =
                    d[0](w(a - 1), b, c) - d[0](w(a + 1), b, c) + d[1](a, w(b - 1), c) - d[1](a, w(b + 1), c) + d[2](a, b, w(c - 1)) - d[2](a, b, w(c + 1));
    // (5 Mpc, where the box is that much larger: collapsed matter's motion within its halo is not the initial density's)
    const double sigma = std::clamp(5.0 / box * double(m), 1.0, double(m) / 10);
    gaussian_smooth(was, sigma, Edge::wrap), gaussian_smooth(now, sigma, Edge::wrap);
    double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
    for (size_t i = 0; i < now.v.size(); i++) {
        const double p = was.v[i], q = now.v[i];
        x += p, y += q, xx += p * p, yy += q * q, xy += p * q;
    }
    const double N = double(now.v.size()), vx = xx / N - x / N * x / N, vy = yy / N - y / N * y / N;
    return vx > 0 && vy > 0 ? (xy / N - x / N * y / N) / std::sqrt(vx * vy) : 0.0;
}
}  // namespace

Skeleton compute(const Inputs& in, double smoothing, Progress* progress) {
    if (!(smoothing >= 0.999 * least_smoothing(in))) throw std::runtime_error("the particles do not resolve so little smoothing");
    const int n = nodes_for(in.box, smoothing);
    const int64_t cells = int64_t(n) * n * n;
    if (const double free = available_memory_bytes(), needs = need_bytes(in, smoothing); free > 0 && needs > free)
        throw std::runtime_error("needs " + gb::memory(needs) + " of memory, " + gb::memory(free) + " free");
    std::vector<double> x;
    std::vector<uint64_t> id;
    std::vector<int32_t> plane;

    // 1. the initial density contrast on the mesh (piecewise-cubic-spline mass assignment), each particle's place kept
    const Particles ic(in.ics);
    const int64_t ids = ic.n / 4;                       // (a first pass over the IDs alone: a quarter of a particle's bytes)
    stage(progress, "reading the initial conditions", ids + ic.n);
    StartPlaces places(ic, progress);
    Grid<float> rho = large_grid<float>(3, n, n, n);
    const float each = float(double(cells) / double(ic.n));
    for (int64_t r = 0; r < ic.n; r += kChunk) {
        check(progress);
        const int64_t m = std::min(kChunk, ic.n - r);
        ic.read(r, m, id), ic.read(r, m, x);
        plane.resize(size_t(m));
        pieces(m, progress, [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; i++) {
                double* f = &x[size_t(3 * i)];
                for (int k = 0; k < 3; k++) f[k] = wrap1(f[k] / ic.box);
                places.put(r + i, id[size_t(i)], f);
                for (int k = 0; k < 3; k++) f[k] *= n;
                plane[size_t(i)] = std::min(n - 1, int(f[0]));
            }
        });
        by_blocks(m, n, plane, [&](int64_t i) {
            double w[3][4];
            int at[3][4];
            for (int k = 0; k < 3; k++) {
                const double u = x[size_t(3 * i + k)];
                const int j = std::min(n - 1, int(u));
                const double t = u - j, s = 1 - t;
                w[k][0] = s * s * s / 6, w[k][1] = (4 - 6 * t * t + 3 * t * t * t) / 6;
                w[k][2] = (4 - 6 * s * s + 3 * s * s * s) / 6, w[k][3] = t * t * t / 6;
                for (int z = 0; z < 4; z++) at[k][z] = (j - 1 + z + n) % n;
            }
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++) {
                    float* row = &rho.v[size_t((int64_t(at[0][a]) * n + at[1][b]) * n)];
                    const double wab = each * w[0][a] * w[1][b];
                    for (int c = 0; c < 4; c++) row[at[2][c]] += float(wab * w[2][c]);
                }
        }, progress);
        if (progress) progress->done = ids + r + m;
    }
    check(progress);
    places.done();
    int64_t empty = 0;
#pragma omp parallel for reduction(+ : empty)
    for (int64_t i = 0; i < cells; i++) empty += rho.v[size_t(i)] <= 0.f;
    if (empty > cells / 100) throw Refused("the initial conditions do not fill the box evenly");

    // 2. the second derivatives of the displacement potential: k_a k_b / k^2 times the smoothed contrast, at the
    // snapshot's linear growth
    check(progress);
    stage(progress, "smoothing the initial density", 6);
#pragma omp parallel for
    for (int64_t i = 0; i < cells; i++) rho.v[size_t(i)] -= 1.f;
    const int M = std::max(4, std::min(n, int(std::cbrt(double(ic.n)) + 1e-6)));        // (step 4's mesh)
    // the density contrast the matter starts from, on a coarse mesh: not smoothed, the check is the same at any smoothing
    Grid<float> was = coarse(rho.v, n, std::min({48, n, M}), 1, 0);
    double sum2 = 0;
    for (float v : was.v) sum2 += double(v) * v;
    if (!(sum2 / double(was.v.size()) * in.growth * in.growth > 1e-6))
        throw Refused("the initial conditions hold no density fluctuations");
    std::array<std::vector<float>, 6> H;
    {
        const PlannerThreads all(omp_get_max_threads());
        SpectrumD F(rho, 1.0);
        rho.release();
        check(progress);
        const double s2 = std::pow(smoothing / in.box * n, 2);
        F.apply([&](double a, double b, double c) {
            const double k2 = a * a + b * b + c * c;
            if (k2 == 0) return 0.0;
            double window = 1;                          // the mass assignment's own smoothing, taken out
            for (double k : {a, b, c})
                if (k != 0) window *= std::pow(std::sin(0.5 * k) / (0.5 * k), 4);
            return in.growth / k2 * std::exp(-0.5 * k2 * s2) / window;
        });
        int m = 0;
        for (int a = 0; a < 3; a++)
            for (int b = a; b < 3; b++, m++) {
                check(progress);
                H[size_t(m)] = F.filtered([&](double k0, double k1, double k2) {
                    const double k[3] = {k0, k1, k2};
                    return k[a] * k[b];
                }, m == 5).v;
                if (progress) progress->done = m + 1;
            }
    }

    // 3. the walls and lines in the initial conditions
    Sheets S = sheets(H, n, progress, kMostTriangles);
    for (auto& c : H) std::vector<float>().swap(c);

    // 4. how far the particles have moved since, averaged on a mesh with a particle or more a cell (cloud in cell)
    const Particles now(in.snapshot);
    const int64_t MM = int64_t(M) * M;
    std::vector<float> move, weight;
    large_zeros(move, 3 * MM * M), large_zeros(weight, MM * M);
    std::vector<float> d;
    int64_t found = 0;
    stage(progress, "reading the snapshot", now.n);
    for (int64_t r = 0; r < now.n; r += kChunk) {
        check(progress);
        const int64_t m = std::min(kChunk, now.n - r);
        now.read(r, m, id), now.read(r, m, x);
        plane.assign(size_t(m), -1);
        d.resize(size_t(3 * m));
        std::atomic<int64_t> got{0};
        pieces(m, progress, [&](int64_t i0, int64_t i1) {
            int64_t mine = 0;
            for (int64_t i = i0; i < i1; i++) {
                double q[3];
                if (!places.find(id[size_t(i)], q)) continue;
                mine++;
                double* f = &x[size_t(3 * i)];
                for (int k = 0; k < 3; k++) {
                    const double s = f[k] / now.box - q[k];
                    d[size_t(3 * i + k)] = float(s - std::floor(s + 0.5));
                    f[k] = q[k] * M;
                }
                plane[size_t(i)] = std::min(M - 1, int(f[0]));
            }
            got += mine;
        });
        found += got.load();
        by_blocks(m, M, plane, [&](int64_t i) {
            int at[3][2];
            double w[3][2];
            for (int k = 0; k < 3; k++) {
                const double u = x[size_t(3 * i + k)];
                const int j = std::min(M - 1, int(u));
                w[k][1] = u - j, w[k][0] = 1 - w[k][1];
                at[k][0] = j, at[k][1] = j + 1 == M ? 0 : j + 1;
            }
            for (int z = 0; z < 8; z++) {
                const size_t c = size_t((int64_t(at[0][z >> 2]) * M + at[1][z >> 1 & 1]) * M + at[2][z & 1]);
                const float ww = float(w[0][z >> 2] * w[1][z >> 1 & 1] * w[2][z & 1]);
                weight[c] += ww;
                for (size_t k = 0; k < 3; k++) move[3 * c + k] += ww * d[size_t(3 * i) + k];
            }
        }, progress);
        if (progress) progress->done = r + m;
    }
    Skeleton out;
    out.smoothing = smoothing, out.box = in.box, out.growth = in.growth, out.nodes = n;
    out.matched = double(found) / double(now.n);
    if (out.matched < 0.9)
        throw Refused("only " + std::to_string(int(100 * out.matched)) + "% of the snapshot's particles are in the "
                                 "initial conditions");
    if (double(found) < 0.8 * double(ic.n))
        throw Refused("the snapshot holds only " + std::to_string(int(100 * double(found) / double(ic.n))) +
                                 "% of the initial conditions' particles");
    // (a node no particle came near takes its neighbours' mean, from the filled ones outwards)
    for (int pass = 0; pass < M; pass++) {
        std::vector<int64_t> holes;
        for (int64_t c = 0; c < MM * M; c++)
            if (!(weight[size_t(c)] > 1e-3f)) holes.push_back(c);
        if (holes.empty()) break;
        std::vector<float> fill(4 * holes.size(), 0.f);
        for (size_t j = 0; j < holes.size(); j++) {
            const int64_t c = holes[j], i[3] = {c / MM, c / M % M, c % M};
            for (int k = 0; k < 3; k++)
                for (int s : {-1, 1}) {
                    int64_t e[3] = {i[0], i[1], i[2]};
                    e[k] = (e[k] + s + M) % M;
                    const size_t b = size_t((e[0] * M + e[1]) * M + e[2]);
                    if (!(weight[b] > 1e-3f)) continue;
                    fill[4 * j + 3] += 1;
                    for (size_t z = 0; z < 3; z++) fill[4 * j + z] += move[3 * b + z] / weight[b];
                }
        }
        for (size_t j = 0; j < holes.size(); j++) {
            if (fill[4 * j + 3] == 0) continue;
            const size_t c = size_t(holes[j]);
            weight[c] = 1;
            for (size_t z = 0; z < 3; z++) move[3 * c + z] = fill[4 * j + z] / fill[4 * j + 3];
        }
    }
#pragma omp parallel for
    for (int64_t c = 0; c < MM * M; c++)
        for (size_t k = 0; k < 3; k++) move[3 * size_t(c) + k] /= std::max(1e-3f, weight[size_t(c)]);

    check(progress);
    out.follows = follows(std::move(was), move, M, in.box);
    if (!(out.follows >= 0.5)) throw Refused("these initial conditions are of another run: the matter has not moved as they say");

    // 5. the walls and lines moved to the snapshot, and the walls' normals there
    stage(progress, "moving the walls", 1);
    auto moved = [&](const double q[3], double e[3]) {  // a place in nodes -> where it is now, a fraction of the box
        int64_t at[3][2];
        double w[3][2];
        for (int k = 0; k < 3; k++) {
            const double u = wrap1(q[k] / n) * M;
            const int64_t j = std::min<int64_t>(M - 1, int64_t(u));
            w[k][1] = u - double(j), w[k][0] = 1 - w[k][1];
            at[k][0] = j, at[k][1] = j + 1 == M ? 0 : j + 1;
        }
        double s[3] = {0, 0, 0};
        for (int z = 0; z < 8; z++) {
            const size_t c = size_t((at[0][z >> 2] * M + at[1][z >> 1 & 1]) * M + at[2][z & 1]);
            const double ww = w[0][z >> 2] * w[1][z >> 1 & 1] * w[2][z & 1];
            for (size_t k = 0; k < 3; k++) s[k] += ww * move[3 * c + k];
        }
        for (int k = 0; k < 3; k++) e[k] = q[k] / n + s[k];
    };
    const int64_t nv = int64_t(S.l1.size());
    out.x.resize(size_t(3 * nv)), out.l1 = std::move(S.l1);
#pragma omp parallel for
    for (int64_t i = 0; i < nv; i++) {
        double e[3];
        moved(&S.x[size_t(3 * i)], e);
        for (int k = 0; k < 3; k++) {
            const float f = float(wrap1(e[k]));
            out.x[size_t(3 * i + k)] = f < 1.f ? f : 0.f;
        }
    }
    std::vector<double>().swap(S.x);
    check(progress);
    // (the flow has torn a triangle whose corners lie further apart than twice the smoothing: left out)
    const double torn = std::pow(2 * smoothing / in.box, 2);
    std::vector<float> normal(size_t(3 * nv), 0.f);
    out.tri.reserve(S.tri.size());
    for (size_t t = 0; t + 2 < S.tri.size(); t += 3) {
        const uint32_t c[3] = {S.tri[t], S.tri[t + 1], S.tri[t + 2]};
        double e[2][3], far = 0;
        for (int j = 0; j < 2; j++) {
            double r2 = 0;
            for (size_t k = 0; k < 3; k++) {
                const double s = double(out.x[3 * size_t(c[j + 1]) + k]) - out.x[3 * size_t(c[0]) + k];
                e[j][k] = s - std::floor(s + 0.5), r2 += e[j][k] * e[j][k];
            }
            far = std::max(far, r2);
        }
        if (far > torn) continue;
        out.tri.insert(out.tri.end(), c, c + 3);
        const double f[3] = {e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2],
                             e[0][0] * e[1][1] - e[0][1] * e[1][0]};
        for (uint32_t v : c) {                          // (the wall has two sides: each face turned to its corner's first)
            float* w = &normal[3 * size_t(v)];
            const double same = f[0] * w[0] + f[1] * w[1] + f[2] * w[2] < 0 ? -double(n) * n : double(n) * n;
            for (int k = 0; k < 3; k++) w[k] += float(same * f[k]);
        }
    }
    out.normal.resize(size_t(3 * nv));
    for (int64_t i = 0; i < nv; i++) {
        const float* w = &normal[size_t(3 * i)];
        const double l = std::sqrt(double(w[0]) * w[0] + double(w[1]) * w[1] + double(w[2]) * w[2]);
        for (int k = 0; k < 3; k++) out.normal[size_t(3 * i + k)] = int8_t(l > 0 ? std::lround(127 * w[k] / l) : k == 2 ? 127 : 0);
    }
    auto lines = [&](const std::vector<double>& from, std::vector<float>& to) {
        for (size_t i = 0; i + 5 < from.size(); i += 6) {
            double e[2][3], r2 = 0;
            moved(&from[i], e[0]), moved(&from[i + 3], e[1]);
            for (int k = 0; k < 3; k++) r2 += (e[1][k] - e[0][k]) * (e[1][k] - e[0][k]);
            if (r2 > torn) continue;
            for (int j = 0; j < 2; j++)
                for (int k = 0; k < 3; k++) to.push_back(float(e[j][k] - std::floor(e[0][k])));
        }
    };
    check(progress);
    lines(S.swallowtail, out.swallowtail), lines(S.umbilic, out.umbilic);
    check(progress);
    if (progress) progress->done = 1;
    return out;
}

// ---------------------------------------------------------------------------------------------- kept on disk
void write(const Skeleton& s, const Inputs& in, const std::string& path) {
    std::error_code ec;
    if (const auto dir = fs::path(path).parent_path(); !dir.empty()) fs::create_directories(dir, ec);
    const std::string tmp = path + "." + std::to_string(::getpid()) + ".partial";
    const h5::Gate gate;
    try {
        h5::quiet();
        h5::Id f = h5::create_file(tmp);
        h5::Id head = h5::create_group(f, "Header");
        h5::set_attr_i64(head, "Version", kVersion);
        h5::set_attr_f64(head, "Smoothing_Mpc", s.smoothing);
        h5::set_attr_f64(head, "BoxSize_Mpc", s.box);
        h5::set_attr_f64(head, "LinearGrowth", s.growth);
        h5::set_attr_f64(head, "MatchedParticles", s.matched);
        h5::set_attr_f64(head, "MotionFollows", s.follows);
        h5::set_attr_i64(head, "MeshNodes", s.nodes);
        auto text = [&](const char* name, const std::string& v) {
            const h5::Id type(H5Tcopy(H5T_C_S1)), space(H5Screate(H5S_SCALAR));
            H5Tset_size(type, std::max<size_t>(1, v.size()));
            H5Tset_cset(type, H5T_CSET_UTF8);
            const h5::Id a(H5Acreate2(head, name, type, space, H5P_DEFAULT, H5P_DEFAULT));
            if (!a.ok() || H5Awrite(a, type, v.data()) < 0) throw h5::Error("cannot write " + std::string(name));
        };
        text("Snapshot", in.snapshot), text("InitialConditions", in.ics);
        auto data = [&](const char* name, hid_t type, const void* from, size_t count, hsize_t cols) {
            const std::vector<hsize_t> dims = cols > 1 ? std::vector<hsize_t>{count / cols, cols} : std::vector<hsize_t>{count};
            const h5::Id d = h5::create_dataset(f, name, type, dims);
            if (count) h5::write_rows(d, 0, dims[0], type, from);
        };
        data("Corners", H5T_NATIVE_FLOAT, s.x.data(), s.x.size(), 3);
        data("Normals", H5T_NATIVE_INT8, s.normal.data(), s.normal.size(), 3);
        data("Lambda1", H5T_NATIVE_FLOAT, s.l1.data(), s.l1.size(), 1);
        data("Triangles", H5T_NATIVE_UINT32, s.tri.data(), s.tri.size(), 3);
        data("Swallowtail", H5T_NATIVE_FLOAT, s.swallowtail.data(), s.swallowtail.size(), 6);
        data("Umbilic", H5T_NATIVE_FLOAT, s.umbilic.data(), s.umbilic.size(), 6);
        head.close();
        if (!f.close()) throw h5::Error("cannot write " + path);
        put_in_place(tmp, path);
    } catch (...) {
        fs::remove(tmp, ec);
        throw;
    }
}

Skeleton read(const std::string& path) {
    const h5::Gate gate;
    h5::quiet();
    const h5::Id f = h5::open_file(path);
    const h5::Id head = h5::open_group(f, "Header");
    if (h5::attr_ints(head, "Version").at(0) != kVersion) throw std::runtime_error(file_name(path) + " is of another version");
    Skeleton s;
    s.smoothing = h5::attr_doubles(head, "Smoothing_Mpc").at(0), s.box = h5::attr_doubles(head, "BoxSize_Mpc").at(0);
    s.growth = h5::attr_doubles(head, "LinearGrowth").at(0), s.matched = h5::attr_doubles(head, "MatchedParticles").at(0);
    s.follows = h5::attr_doubles(head, "MotionFollows").at(0);
    s.nodes = int(h5::attr_ints(head, "MeshNodes").at(0));
    auto data = [&](const char* name, hid_t type, auto& to, hsize_t cols) {
        const h5::Id d = h5::open_dataset(f, name);
        const auto sh = h5::shape_of(d);
        if (sh.row_elems() != cols) throw std::runtime_error(file_name(path) + ": " + name + " has another shape");
        to.resize(size_t(sh.rows() * cols));
        if (!to.empty()) h5::read_rows(d, 0, sh.rows(), type, to.data());
    };
    data("Corners", H5T_NATIVE_FLOAT, s.x, 3);
    data("Normals", H5T_NATIVE_INT8, s.normal, 3);
    data("Lambda1", H5T_NATIVE_FLOAT, s.l1, 1);
    data("Triangles", H5T_NATIVE_UINT32, s.tri, 3);
    data("Swallowtail", H5T_NATIVE_FLOAT, s.swallowtail, 6);
    data("Umbilic", H5T_NATIVE_FLOAT, s.umbilic, 6);
    if (s.x.size() != 3 * s.l1.size() || s.normal.size() != s.x.size() ||
        std::any_of(s.tri.begin(), s.tri.end(), [&](uint32_t c) { return size_t(c) >= s.l1.size(); }))
        throw std::runtime_error(file_name(path) + ": its triangles do not fit its corners");
    return s;
}

namespace {
constexpr double kDiskCap = 4e9;                        // bytes of kept skeletons
constexpr size_t kInMemory = 2;
std::mutex& g_lock = *new std::mutex;                   // (never destroyed: worker threads may outlive main)
std::list<std::pair<std::string, std::shared_ptr<const Skeleton>>>& g_memory =
    *new std::list<std::pair<std::string, std::shared_ptr<const Skeleton>>>;
std::map<std::string, std::string>& g_refused = *new std::map<std::string, std::string>;       // kept_file -> why there is none

void touch(const std::string& path) {
    std::error_code ec;
    fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
}
}  // namespace

std::string kept_file(const Inputs& in, double smoothing) {
    std::string key = "v" + std::to_string(kVersion);
    for (const std::string& f : {in.snapshot, in.ics}) {
        const auto st = file_stamp(f);
        key += "|" + canonical_path(f) + "|" + std::to_string(st.size) + "|" + std::to_string(st.mtime_ns);
    }
    key += "|" + fmt_g(smoothing, 9) + "|" + fmt_g(in.box, 9) + "|" + fmt_g(in.growth, 9);
    return cache_root() + "/skeleton/" + fs::path(in.snapshot).stem().generic_string() + "." + fmt_g(smoothing, 4) + "Mpc." +
           sha1_hex(key.data(), key.size()).substr(0, 16) + ".hdf5";
}

bool kept(const Inputs& in, double smoothing) {
    const std::string path = kept_file(in, smoothing);
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (const auto& [k, s] : g_memory)
            if (k == path) return true;
    }
    return file_stamp(path).ok();
}

std::shared_ptr<const Skeleton> skeleton(const Inputs& in, double smoothing, Progress* progress) {
    const std::string path = kept_file(in, smoothing);
    {
        std::lock_guard<std::mutex> l(g_lock);
        if (const auto no = g_refused.find(path); no != g_refused.end()) throw Refused(no->second);
        for (auto it = g_memory.begin(); it != g_memory.end(); ++it)
            if (it->first == path) {
                g_memory.splice(g_memory.end(), g_memory, it);
                return g_memory.back().second;
            }
    }
    std::shared_ptr<const Skeleton> s;
    if (file_stamp(path).ok()) {
        try {
            s = std::make_shared<const Skeleton>(read(path));
            touch(path);
        } catch (const std::exception&) {               // (cut short or of another version: made again)
        }
    }
    if (!s) {
        try {
            s = std::make_shared<const Skeleton>(compute(in, smoothing, progress));
        } catch (const Refused& e) {
            std::lock_guard<std::mutex> l(g_lock);
            g_refused[path] = e.what();
            throw;
        }
        check(progress);
        try {
            write(*s, in, path);
            prune_kept(path, kDiskCap);
        } catch (const std::exception&) {               // (no room for it: it is in memory)
        }
    }
    if (vol::volumes_capped()) return s;                // (a job runs)
    std::lock_guard<std::mutex> l(g_lock);
    g_memory.emplace_back(path, s);
    while (g_memory.size() > kInMemory) g_memory.pop_front();
    return s;
}

int64_t drop() {
    std::lock_guard<std::mutex> l(g_lock);
    int64_t b = 0;
    for (const auto& [k, s] : g_memory) b += s->bytes();
    free_later(g_memory);
    g_refused.clear();
    return b;
}

}  // namespace lamina::explore::skel
