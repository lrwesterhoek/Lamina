// Explore's flow lines (explore_flow.h).
#include "explore_flow.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include "../../env_knobs.h"
#include "../../posix_compat.h"
#include <cerrno>
#include <thread>
#include <omp.h>

#include "../grids/block_reader.h"
#include "../base/cancel.h"
#include "coarse_preview.h"
#include "cube_cache.h"
#include "explore_slice.h"
#include "grid_planes.h"
#include "../base/h5util.h"
#include "../base/npstats.h"
#include "../base/numpy_ops.h"
#include "../base/free_later.h"
#include "particle_rows.h"
#include "../grids/pointstack.h"
#include "../base/util.h"
#include "work_turns.h"

namespace lamina::explore::flow {

namespace fs = std::filesystem;

Settings& settings() {
    static Settings s = [] {
        Settings t;
        if (const char* e = Env::value("LAMINA_FLOW_N"))     // the quick flow resolution (tests use a small one)
            if (const long long v = std::atoll(e); v >= 2) t.flow_n = v;
        return t;
    }();
    return s;
}

namespace {

void check(Progress* p) {
    if (is_cancelled(cancel_flag()) || (p && (p->cancel.load() || (p->cancel_too && p->cancel_too->load())))) throw Cancelled();
}
// the flag for a pass that reads one: another job's, else the request's own, else the thread's
const std::atomic<bool>* stop_of(const Progress* p) {
    return p ? (p->cancel_too ? p->cancel_too : &p->cancel) : cancel_flag();
}
void say(Progress* p, const std::string& t) {
    if (p && p->say) p->say(t);
}

// np.linspace(start, stop, num): i * step + start, the last one 'stop' exactly
std::vector<double> linspace(double start, double stop, int64_t num) {
    std::vector<double> y(std::max<int64_t>(num, 0));
    const int64_t div = num - 1;
    const double delta = stop - start;
    if (div > 0) {
        const double step = delta / double(div);
        if (step == 0) {
            for (int64_t i = 0; i < num; i++) y[i] = double(i) / double(div) * delta + start;
        } else {
            for (int64_t i = 0; i < num; i++) y[i] = double(i) * step + start;
        }
        y[num - 1] = stop;
    } else if (num == 1) {
        y[0] = 0.0 * delta + start;
    }
    return y;
}

std::vector<double> unique_sorted(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// np.searchsorted(a, v, side='right')
int64_t search_right(const std::vector<double>& a, double v) {
    return int64_t(std::upper_bound(a.begin(), a.end(), v) - a.begin());
}

int64_t mtime_ns(const struct stat& st) {
#ifdef __APPLE__
    return int64_t(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
    return int64_t(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
}

std::string base_name(const std::string& p) { return fs::path(p).filename().generic_string(); }
std::runtime_error cannot_read(const std::string& name) { return std::runtime_error(name + " cannot be read"); }
std::runtime_error incomplete(const std::string& name) { return std::runtime_error(name + " is incomplete: make this grid again"); }

// ---- .npy (numpy format 1.0, '<f4', C order): the flow grids kept in the user cache
bool load_npy_f4(const std::string& path, const std::vector<int64_t>& shape, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    uint32_t hlen = 0;
    if (magic[6] == 1) {
        unsigned char b[2];
        if (!f.read(reinterpret_cast<char*>(b), 2)) return false;
        hlen = b[0] | (b[1] << 8);
    } else {
        unsigned char b[4];
        if (!f.read(reinterpret_cast<char*>(b), 4)) return false;
        hlen = b[0] | (b[1] << 8) | (b[2] << 16) | (uint32_t(b[3]) << 24);
    }
    std::string h(hlen, '\0');
    if (!f.read(h.data(), hlen)) return false;
    if (h.find("'descr': '<f4'") == std::string::npos || h.find("'fortran_order': False") == std::string::npos)
        return false;
    const auto s = h.find("'shape': (");
    if (s == std::string::npos) return false;
    const auto e = h.find(')', s);
    std::vector<int64_t> got;
    std::stringstream ss(h.substr(s + 10, e - s - 10));
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok.erase(std::remove(tok.begin(), tok.end(), ' '), tok.end());
        if (!tok.empty()) got.push_back(std::stoll(tok));
    }
    if (got != shape) return false;
    int64_t count = 1;
    for (int64_t k : shape) count *= k;
    out.resize(count);
    return bool(f.read(reinterpret_cast<char*>(out.data()), count * 4));
}

void save_npy_f4(std::ostream& f, const std::vector<int64_t>& shape, const std::vector<float>& v) {
    std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); i++) h += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
    if (shape.size() > 1) h.resize(h.size());
    h += "), }";
    const size_t total = 10 + h.size() + 1;
    h += std::string((64 - total % 64) % 64, ' ') + "\n";
    f.write("\x93NUMPY\x01\x00", 8);
    const uint16_t n = uint16_t(h.size());
    const char b[2] = {char(n & 0xff), char(n >> 8)};
    f.write(b, 2);
    f.write(h.data(), std::streamsize(h.size()));
    f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4));
}

// the velocity grid of 'src' block-averaged by f along every axis, (m,)*d + (d,) float32. With a
// density grid 'den' (same cells), also the blocks' mean density, and with 'mass' the velocity is the blocks' matter
// velocity sum(rho v) / sum(rho) instead of the plain (volume) mean.
struct Blocks {
    std::vector<float> v, rho;
};
// Row of blocks 'bj' of output x-layer 'bi': v[q] (and the density r[q], or none) are the rows of n cells it takes of
// its f input x-layers, those of the first after another, then the second's. Every input cell (i, j[, l]) adds to its
// block (i/f, j/f[, l/f]) in the same order as one thread would add them (i, then j, l)
template <class T, int D>
void average_row(const std::vector<const T*>& vs, const std::vector<const T*>& rs, int64_t n, int64_t f, bool mass,
                 double per, Blocks& out, int64_t bi, int64_t bj) {
    const int64_t m = n / f, lines = D == 3 ? m : 1;         // block rows an output layer
    const int64_t across = D == 3 ? f : 1;                   // input rows an input layer
    struct Sum {                         // a block's sums: the velocity, the density, density x velocity
        double v[D] = {}, r = 0, w[D] = {};
    };
    thread_local std::vector<Sum> sums;
    sums.assign(size_t(m), Sum{});
    for (int64_t i = 0; i < f; i++)
        for (int64_t j = 0; j < across; j++) {
            const T* a = vs[size_t(i)] + j * n * D;
            const T* b = rs.empty() ? nullptr : rs[size_t(i)] + j * n;
            Sum* to = sums.data();
            if (!b) {
                for (int64_t c = 0; c < m; c++, a += f * D) {
                    Sum s = to[c];
                    for (int64_t l = 0; l < f; l++)
                        for (int q = 0; q < D; q++) s.v[q] += double(a[l * D + q]);
                    to[c] = s;
                }
                continue;
            }
            for (int64_t c = 0; c < m; c++, a += f * D, b += f) {
                Sum s = to[c];
                for (int64_t l = 0; l < f; l++) {
                    const double rho = double(b[l]);
                    for (int q = 0; q < D; q++) {
                        const double x = double(a[l * D + q]);
                        s.v[q] += x;
                        s.w[q] += rho * x;
                    }
                    s.r += rho;
                }
                to[c] = s;
            }
        }
    const size_t base = size_t((bi * lines + bj) * m);
    for (int64_t c = 0; c < m; c++) {
        const Sum& s = sums[size_t(c)];
        const bool weighted = mass && s.r > 0;
        for (int q = 0; q < D; q++)
            out.v[(base + size_t(c)) * D + size_t(q)] = float(weighted ? s.w[q] / s.r : s.v[q] / per);
        if (!rs.empty()) out.rho[base + size_t(c)] = float(s.r / per);
    }
}
Blocks read_blocks(const OutputSet& src, int64_t f, Progress* prog, const FieldFile* den, bool mass) {
    const FieldFile* ff = src.file("velocity");
    const int64_t n = src.n;
    const int d = src.dim, item = src.bytes;
    const std::string name = base_name(ff->path);
    std::ifstream fh(ff->path, std::ios::binary);
    if (!fh) throw cannot_read(name);
    fh.seekg(0, std::ios::end);
    const int64_t size = int64_t(fh.tellg());
    std::ifstream dh;
    if (den) {
        dh.open(den->path, std::ios::binary);
        dh.seekg(0, std::ios::end);
        int64_t want = item;
        for (int k = 0; k < d; k++) want *= n;
        if (!dh || int64_t(dh.tellg()) != want) den = nullptr;     // not this grid's density: volume means
    }
    if (!den) mass = false;
    int64_t layer = d;                          // values per x-layer
    for (int k = 0; k < d - 1; k++) layer *= n;
    const int64_t dlayer = layer / d;
    Blocks out;
    const int64_t m = n / f;
    if (size != n * layer * item) throw incomplete(name);
    const int64_t k = std::max<int64_t>(1, settings().slab_bytes / (f * layer * item));
    int64_t cells = 1;
    for (int q = 0; q < d; q++) cells *= m;
    out.v.resize(static_cast<size_t>(cells * d));
    if (den) out.rho.resize(static_cast<size_t>(cells));
    double per = 1;
    for (int q = 0; q < d; q++) per *= double(f);
    // the grids in memory (the cube cache's: Explore loads the shown grids whole; the file cache's) are read there, a
    // few rows at a time; else off the files: a slab of x-layers at a time, in 4 parts side by side
    const auto vmem = f > 1 ? CachedGrid::of(ff->path, size) : nullptr;
    const auto dmem = f > 1 && den ? CachedGrid::of(den->path, size / d) : nullptr;
    std::vector<char> vbuf, dbuf;
    auto read_part = [](const std::string& path, const std::string& label, char* dst, int64_t count, int64_t offset) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw cannot_read(label);
        while (count > 0) {
            const ssize_t r = ::pread(fd, dst, size_t(std::min<int64_t>(count, int64_t(1) << 30)), off_t(offset));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                ::close(fd);
                throw incomplete(label);
            }
            dst += r, count -= r, offset += r;
        }
        ::close(fd);
    };
    auto bytes_of = [&](const std::string& path, const std::string& label, const std::shared_ptr<const CubeBytes>& cube,
                        std::vector<char>& buf, int64_t offset, int64_t count) -> const char* {
        if (cube && int64_t(cube->size()) >= offset + count) return cube->data() + offset;
        buf.resize(size_t(count));
        const int64_t part = (count + 3) / 4;
        std::exception_ptr err;
        std::mutex mu;
        std::vector<std::thread> ts;
        for (int64_t p0 = 0; p0 < count; p0 += part)
            ts.emplace_back([&, p0] {
                try {
                    read_part(path, label, buf.data() + p0, std::min(part, count - p0), offset + p0);
                } catch (...) {
                    std::lock_guard<std::mutex> l(mu);
                    if (!err) err = std::current_exception();
                }
            });
        for (auto& t : ts) t.join();
        if (err) std::rethrow_exception(err);
        return buf.data();
    };
    auto value = [item](const char* base, int64_t i) {
        if (item == 4) {
            float x;
            std::memcpy(&x, base + i * 4, 4);
            return double(x);
        }
        double x;
        std::memcpy(&x, base + i * 8, 8);
        return x;
    };
    if (f == 1) {
        // the grid's own cells: a 1024^3 velocity grid is 12.9 GB, so read in 256 MB slabs, 4 reads side by side
        // (or copied from the cube cache when Explore holds the grid), straight into float32
        const int64_t count = layer * n;
        out.v.resize(static_cast<size_t>(count));
        if (den) out.rho.resize(static_cast<size_t>(count / d));
        const auto vc = kept_cube(ff->path);
        const auto dc = den ? kept_cube(den->path) : nullptr;
        const int64_t chunk = std::max<int64_t>(1, (int64_t(256) << 20) / (item * layer)) * layer;
        for (int64_t i0 = 0; i0 < count; i0 += chunk) {
            check(prog);
            const int64_t c = std::min(chunk, count - i0);
            const char* vb = bytes_of(ff->path, name, vc, vbuf, i0 * item, c * item);
            if (item == 4) std::memcpy(out.v.data() + i0, vb, size_t(c) * 4);
            else
                for (int64_t i = 0; i < c; i++) out.v[size_t(i0 + i)] = float(value(vb, i));
            if (den) {
                const char* db = bytes_of(den->path, base_name(den->path), dc, dbuf, i0 / d * item, c / d * item);
                for (int64_t i = 0; i < c / d; i++) out.rho[size_t(i0 / d + i)] = float(value(db, i));
            }
        }
        return out;
    }
    for (int64_t b0 = 0; b0 < m; b0 += k) {
        check(prog);
        const int64_t b1 = std::min(m, b0 + k);
        const int64_t i0 = b0 * f, layers = (b1 - b0) * f;
        const char* vb = vmem ? nullptr
                              : bytes_of(ff->path, name, nullptr, vbuf, i0 * layer * item, layers * layer * item);
        const char* rb = !den || dmem ? nullptr
                                      : bytes_of(den->path, base_name(den->path), nullptr, dbuf, i0 * dlayer * item,
                                                 layers * dlayer * item);
        auto slab = [&](auto t, auto dims) {
            using T = decltype(t);
            constexpr int D = decltype(dims)::value;
            // some rows of blocks of an output layer at a time: what they take of its f input layers, 32 rows each
            const int64_t lines = D == 3 ? m : 1, across = D == 3 ? f : 1, few = std::max<int64_t>(1, 32 / across);
            const int64_t parts = (lines + few - 1) / few, bytes = item, first = i0;   // (clang: not through two lambdas)
            std::exception_ptr err;
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
            for (int64_t bi = b0; bi < b1; bi++)
                for (int64_t p = 0; p < parts; p++) {
                    try {
                        const int64_t bj0 = p * few, bj1 = std::min(lines, bj0 + few), rows = (bj1 - bj0) * across;
                        thread_local std::vector<std::vector<char>> held;
                        std::vector<std::vector<char>> own;          // (large blocks': given back at once)
                        auto& bufs = 2 * f * rows * n * D * bytes > (int64_t(16) << 20) ? own : held;
                        bufs.resize(std::max(bufs.size(), size_t(2 * f)));
                        auto rows_at = [&](const std::shared_ptr<const CachedGrid>& mem, const char* read, int64_t i,
                                           int64_t comps, std::vector<char>& buf) {
                            const int64_t row = n * comps * bytes, in = D == 3 ? n * row : row;
                            const int64_t at = i * in + bj0 * across * row;
                            return reinterpret_cast<const T*>(mem ? mem->at(at, rows * row, buf) : read + (at - first * in));
                        };
                        std::vector<const T*> v(static_cast<size_t>(f)), r(den ? size_t(f) : 0);
                        for (int64_t q = 0; q < f; q++) {
                            v[size_t(q)] = rows_at(vmem, vb, bi * f + q, D, bufs[size_t(q)]);
                            if (den) r[size_t(q)] = rows_at(dmem, rb, bi * f + q, 1, bufs[size_t(f + q)]);
                        }
                        for (int64_t bj = bj0; bj < bj1; bj++) {
                            average_row<T, D>(v, r, n, f, mass, per, out, bi, bj);
                            for (auto& x : v) x += across * n * D;
                            for (auto& x : r) x += across * n;
                        }
                    } catch (...) {
#pragma omp critical(lamina_flow_blocks)
                        if (!err) err = std::current_exception();
                    }
                }
            if (err) std::rethrow_exception(err);
        };
        auto of_type = [&](auto t) {
            if (d == 3) slab(t, std::integral_constant<int, 3>{});
            else slab(t, std::integral_constant<int, 2>{});
        };
        if (item == 4) of_type(float{});
        else of_type(double{});
    }
    if (vmem) vmem->check();
    if (dmem) dmem->check();
    return out;
}

struct MemoKey {
    std::string path;
    int64_t size, mtime, m;
    std::optional<double> z;
    bool mass;
    bool operator==(const MemoKey& o) const {
        return path == o.path && size == o.size && mtime == o.mtime && m == o.m && z == o.z && mass == o.mass;
    }
};
std::mutex& memo_mu = *new std::mutex;   // (never destroyed: a thread may still use it at exit)
std::list<std::pair<MemoKey, std::shared_ptr<const FlowGrid>>>& memo = *new std::list<std::pair<MemoKey, std::shared_ptr<const FlowGrid>>>;   // oldest first

bool allclose(const std::vector<double>& a, const std::vector<double>& b) {
    for (size_t i = 0; i < a.size() && i < b.size(); i++)
        if (!(std::fabs(a[i] - b[i]) <= 1e-8 + 1e-5 * std::fabs(b[i]))) return false;
    return a.size() == b.size();
}

std::string fixed2(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

}  // namespace

// (the terms in this order: theory::hubble_of_a's sum rounds otherwise)
double hubble_rate(double a, const theory::Cosmo& c) {
    const double ok = c.curvature ? 1.0 - c.omega_m - c.omega_l : 0.0;
    const double de = c.de.lambda() ? c.omega_l : c.omega_l * dark_energy_density(a, c.de);
    return 100.0 * c.h * std::sqrt(c.omega_m / std::pow(a, 3.0) + ok / (a * a) + de);
}

// ---------------------------------------------------------------------- the flow grid
FlowGrid::FlowGrid(std::vector<float> v_, int d_, int64_t m_, const std::vector<double>& lo_,
                   const std::vector<double>& length_, double a_, bool periodic_, std::optional<double> z_,
                   std::string source_, std::vector<float> rho_)
    : v(std::move(v_)), rho(std::move(rho_)), d(d_), m(m_), a(a_), z(z_), periodic(periodic_), source(std::move(source_)) {
    vp_ = v.data();
    rp_ = rho.empty() ? nullptr : rho.data();
    cells_ = int64_t(v.size()) / d;
    place(lo_, length_);
    fastest();
}

FlowGrid::FlowGrid(std::shared_ptr<const CubeBytes> v_, float scale, std::shared_ptr<const CubeBytes> rho_, int d_,
                   int64_t m_, const std::vector<double>& lo_, const std::vector<double>& length_, double a_,
                   bool periodic_, std::optional<double> z_, std::string source_, std::unique_ptr<BlockReader> reader,
                   std::optional<double> vmax_)
    : d(d_), m(m_), a(a_), z(z_), periodic(periodic_), source(std::move(source_)), map_v_(std::move(v_)),
      map_rho_(std::move(rho_)), scale_(scale), reader_(std::move(reader)) {
    vp_ = reinterpret_cast<const float*>(map_v_->data());
    rp_ = map_rho_ ? reinterpret_cast<const float*>(map_rho_->data()) : nullptr;
    cells_ = 1;
    for (int k = 0; k < d; k++) cells_ *= m;
    place(lo_, length_);
    if (vmax_) vmax = *vmax_;
    else fastest();
}

FlowGrid::FlowGrid(std::vector<float> v_, float scale, int axis, int64_t m_, const std::vector<double>& lo_,
                   const std::vector<double>& length_, double a_, bool periodic_, std::optional<double> z_,
                   std::string source_)
    : v(std::move(v_)), d(3), m(m_), a(a_), z(z_), periodic(periodic_), source(std::move(source_)),
      vmax(std::numeric_limits<double>::quiet_NaN()), scale_(scale), slab_(axis) {
    vp_ = v.data();
    cells_ = 2 * m * m;
    place(lo_, length_);
}

FlowGrid::~FlowGrid() = default;

void FlowGrid::place(const std::vector<double>& lo_, const std::vector<double>& length_) {
    for (int k = 0; k < d; k++) {
        lo[k] = lo_[k];
        length[k] = length_[k];
        h[k] = length[k] / double(m);
    }
}

// the fastest speed: a NaN anywhere makes it NaN (the largest of the rest otherwise); in parts side by side
void FlowGrid::fastest() {
    const int64_t cells = cells_;
    const float* vv = vp_;
    const float sc = scale_;
    const int dd = d;
    auto part = [&](int64_t i0, int64_t i1) {
        double best = -1;
        for (int64_t i = i0; i < i1; i++) {
            double s = 0;
            for (int k = 0; k < dd; k++) {
                const double x = double(vv[i * dd + k] * sc);
                s += x * x;
            }
            if (s > best || std::isnan(s)) best = std::isnan(best) ? best : s;
            if (std::isnan(s)) best = s;
        }
        return best;
    };
    const int64_t chunk = int64_t(1) << 20;
    const int64_t parts = (cells + chunk - 1) / chunk;
    std::vector<double> bests(size_t(std::max<int64_t>(parts, 1)), -1.0);
#pragma omp parallel for schedule(dynamic, 1) if (parts > 1)
    for (int64_t p = 0; p < parts; p++) bests[size_t(p)] = part(p * chunk, std::min(cells, (p + 1) * chunk));
    double best = -1;
    for (double b : bests) {
        if (std::isnan(b)) {
            best = b;
            break;
        }
        best = std::max(best, b);
    }
    vmax = cells ? std::sqrt(best) : 0.0;
}

bool FlowGrid::lost() const {
    return (map_v_ && map_v_->lost()) || (map_rho_ && map_rho_->lost()) || (reader_ && reader_->failed());
}

std::vector<float> FlowGrid::values() const {
    std::vector<float> out(size_t(cells_ * d));
    for (size_t i = 0; i < out.size(); i++) out[i] = vp_[i] * scale_;
    return out;
}

namespace {
// the two cells along axis 'q' whose centres a position lies between (a periodic box wraps, else edge cells); how far
// it is from the first to the second
inline double axis_cells(const FlowGrid& g, int q, double at, int64_t cell[2]) {
    const int64_t m = g.m;
    const double u = (at - g.lo[size_t(q)]) / g.h[size_t(q)] - 0.5;
    const int64_t i0 = int64_t(std::floor(u));
    for (int c = 0; c < 2; c++) {
        int64_t idx = i0 + c;
        if (g.periodic) {
            if (idx < 0 || idx >= m) {
                idx %= m;
                if (idx < 0) idx += m;
            }
        } else {
            idx = std::clamp<int64_t>(idx, 0, m - 1);
        }
        cell[c] = idx;
    }
    return u - double(i0);
}

// trilinear between cell centres of an (m,)*d grid of 'nc' values per cell, at one point
inline void trilinear_at(const FlowGrid& g, const float* vals, int nc, const double* x, float scale, double* out) {
    const int d = g.d;
    const int64_t m = g.m;
    int64_t flat[3][2];                                     // (each axis' two cells, times its stride)
    double f[3];
    int64_t stride = 1;
    for (int q = d - 1; q >= 0; q--) {
        f[q] = axis_cells(g, q, x[q], flat[q]);
        if (q == g.slab()) {                                // (the two planes held: the cell below, the cell above)
            flat[q][0] = 0, flat[q][1] = m * m;
            continue;
        }
        flat[q][0] *= stride, flat[q][1] *= stride;
        stride *= m;
    }
    for (int q = 0; q < nc; q++) out[q] = 0.0;
    for (int corner = 0; corner < (1 << d); corner++) {
        double w = 1.0;
        int64_t cell = 0;
        for (int q = 0; q < d; q++) {
            const int c = (corner >> (d - 1 - q)) & 1;      // itertools.product order: last axis fastest
            cell += flat[q][c];
            w *= c ? f[q] : 1.0 - f[q];
        }
        const float* vv = vals + cell * nc;
        for (int q = 0; q < nc; q++) out[q] += w * double(vv[q] * scale);
    }
}
std::vector<double> trilinear(const FlowGrid& g, const float* vals, int nc, const std::vector<double>& x,
                              float scale = 1.0f) {
    const int64_t k = int64_t(x.size()) / g.d;
    std::vector<double> out(static_cast<size_t>(k * nc));
#pragma omp parallel for schedule(static) if (k >= 512)
    for (int64_t p = 0; p < k; p++) trilinear_at(g, vals, nc, x.data() + p * g.d, scale, out.data() + p * nc);
    return out;
}
}  // namespace

std::vector<double> FlowGrid::sample(const std::vector<double>& x) const { return trilinear(*this, vp_, d, x, scale_); }

void FlowGrid::sample_one(const double* x, double* v) const { trilinear_at(*this, vp_, d, x, scale_, v); }

std::array<double, 3> mean_motion(const FlowGrid& g, const std::array<double, 3>& centre, double radius) {
    std::array<int64_t, 3> i0{0, 0, 0}, n{1, 1, 1};
    const size_t d = size_t(g.d);
    for (size_t a = 0; a < d; a++) {              // the cells whose centres may lie within it, each once
        i0[a] = int64_t(std::floor((centre[a] - radius - g.lo[a]) / g.h[a]));
        n[a] = std::min(g.m, int64_t(std::ceil((centre[a] + radius - g.lo[a]) / g.h[a])) + 1 - i0[a]);
    }
    std::vector<double> x;
    for (int64_t i = 0; i < n[0]; i++)
        for (int64_t j = 0; j < n[1]; j++)
            for (int64_t k = 0; k < n[2]; k++) {
                const std::array<int64_t, 3> at{i0[0] + i, i0[1] + j, i0[2] + k};
                double r2 = 0;
                std::array<double, 3> p{};
                bool in = true;
                for (size_t a = 0; a < d; a++) {
                    p[a] = g.lo[a] + (double(at[a]) + 0.5) * g.h[a];
                    r2 += (p[a] - centre[a]) * (p[a] - centre[a]);
                    in = in && (g.periodic || (at[a] >= 0 && at[a] < g.m));
                }
                if (in && r2 <= radius * radius) x.insert(x.end(), p.begin(), p.begin() + std::ptrdiff_t(d));
            }
    if (x.empty()) x.assign(centre.begin(), centre.begin() + std::ptrdiff_t(d));     // (smaller than a cell)
    g.prepare(x.data(), int64_t(x.size() / d));
    const std::vector<double> v = g.sample(x);
    std::array<double, 3> mean{0, 0, 0}, cells{0, 0, 0};
    for (size_t i = 0; i < v.size(); i++)
        if (std::isfinite(v[i])) mean[i % d] += v[i], cells[i % d]++;
    for (size_t a = 0; a < d; a++) mean[a] /= std::max(1., cells[a]);
    return mean;
}

std::vector<double> FlowGrid::sample_rho(const std::vector<double>& x) const {
    return rp_ ? trilinear(*this, rp_, 1, x) : std::vector<double>{};
}

void FlowGrid::forget() const {
    if (reader_) reader_->forget();
}

void FlowGrid::prepare(const double* x, int64_t k, const std::atomic<bool>* cancel) const {
    if (!reader_) return;
    const int64_t cell = int64_t(d) * 4, last = cell - 1;
    std::vector<int64_t> missing;
#pragma omp parallel if (k >= 512)
    {
        std::vector<int64_t> mine;
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < k; p++) {
            const double* xp = x + p * d;
            int64_t c[3][2];
            bool ok = true;
            for (int q = 0; q < d; q++) ok = ok && std::isfinite(xp[q]);
            if (!ok) continue;                              // (a point lost to a NaN of the grid)
            for (int q = 0; q < d; q++) axis_cells(*this, q, xp[q], c[q]);
            for (int corner = 0; corner < (1 << d); corner++) {
                int64_t at = 0;
                for (int q = 0; q < d; q++) at = at * m + c[q][(corner >> (d - 1 - q)) & 1];
                at *= cell;
                if (reader_->wanted(at)) mine.push_back(at);
                if (reader_->wanted(at + last)) mine.push_back(at + last);
            }
        }
#pragma omp critical(lamina_flow_prepare)
        missing.insert(missing.end(), mine.begin(), mine.end());
    }
    if (!missing.empty()) reader_->read(std::move(missing), cancel);
}

int64_t flow_level(int64_t n, int64_t at_most) {
    const int64_t N = at_most > 0 ? at_most : settings().flow_n;
    if (n <= N) return n;
    int64_t f = (n + N - 1) / N;
    while (n % f) f++;
    return n / f;
}

Source flow_source(const std::shared_ptr<const OutputSet>& o, int64_t at_most) {
    const int64_t m = flow_level(o->n, at_most);
    if (o->dim == 3 && o->n > m) {
        for (int level : {256, 512}) {                    // the coarse copies' sizes (kCoarseLevels), smallest first
            if (level < m || level % m) continue;
            const auto c = coarse_output(o, level);
            if (c && c->has("velocity")) return {c, level / m, "its coarse" + std::to_string(level) + " copy"};
        }
    }
    return {o, o->n / m, "the " + std::to_string(o->n) + (o->dim == 3 ? "³" : "²") + " grid"};
}

bool flow_in_place(const std::shared_ptr<const OutputSet>& o, int64_t at_most) {
    // (off: LAMINA_NO_BLOCK_READS; and LAMINA_NO_MMAP, which has every grid read into memory)
    if (::Env::flag("LAMINA_NO_BLOCK_READS") || ::Env::flag("LAMINA_NO_MMAP")) return false;
    if (!o->file("velocity") || flow_level(o->n, at_most) <= settings().flow_n) return false;
    const Source s = flow_source(o, at_most);
    if (s.f != 1 || s.src->bytes != 4) return false;
    int64_t cells = 1;
    for (int q = 0; q < o->dim; q++) cells *= s.src->n;
    struct stat st{};
    return ::stat(s.src->file("velocity")->path.c_str(), &st) == 0 && int64_t(st.st_size) == cells * o->dim * 4;
}

std::string cache_dir() {
    if (!settings().cache_dir.empty()) return settings().cache_dir;
    return cache_root() + "/flow";            // lamina's cache (LAMINA_CACHE_DIR, else the platform's), as the voids
}

int64_t flow_cache_cap() {
    if (settings().cache_cap_bytes >= 0) return settings().cache_cap_bytes;
    if (const char* e = Env::value("LAMINA_FLOW_CACHE_GB")) return int64_t(std::atof(e) * gb::kMemory);
    return kFlowCacheCap;
}

int64_t prune_flow_cache(const std::set<std::string>& keep) {
    const int64_t cap = flow_cache_cap();
    if (cap <= 0) return 0;
    struct Kept {
        std::string path;
        int64_t size, mtime;
    };
    std::vector<Kept> files;
    int64_t total = 0;
    std::error_code ec;
    for (fs::directory_iterator it(cache_dir(), ec), end; !ec && it != end; it.increment(ec)) {
        const std::string p = it->path().generic_string();
        if (p.size() < 4 || p.compare(p.size() - 4, 4, ".npy") != 0) continue;     // (the grids; vmax/ is tiny)
        struct stat st {};
        if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        files.push_back({p, int64_t(st.st_size), mtime_ns(st)});
        total += int64_t(st.st_size);
    }
    if (total <= cap) return 0;
    std::sort(files.begin(), files.end(), [](const Kept& a, const Kept& b) { return a.mtime < b.mtime; });
    // the least recently used first; never one just written or read (the last 10 minutes: a request carrying path
    // lines through many snapshots keeps every one it needs, though the cap is passed meanwhile)
    const int64_t recent = int64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::system_clock::now().time_since_epoch()).count()) -
                           int64_t(600) * 1000000000;
    int64_t freed = 0;
    for (const Kept& f : files) {
        if (total <= cap) break;
        if (keep.count(f.path) || f.mtime > recent) continue;
        if (fs::remove(f.path, ec)) total -= f.size, freed += f.size;
    }
    return freed;
}

int64_t flow_memo_bytes() {
    // a quarter of the RAM: every snapshot of a 512^3 flow stays held, so moving the slice is quick there too
    double ram = physical_memory_bytes();
    if (!(ram > 0)) ram = double(int64_t(16) << 30);
    return int64_t(std::max(1e9, ram / 4));
}

int64_t flow_grid_bytes(const std::shared_ptr<const OutputSet>& o, int64_t at_most) {
    const Source s = flow_source(o, at_most);
    const int64_t m = s.src->n / s.f;
    int64_t cells = 1;
    for (int q = 0; q < o->dim; q++) cells *= m;
    const FieldFile* den = s.src->file("density");
    const bool rho = den && den->ncomp == 1 && (s.f > 1 || m <= settings().flow_n);
    return cells * (o->dim + (rho ? 1 : 0)) * 4;
}

namespace {
// the lines made last, the least recently used first
struct KeptLines {
    std::string key;
    std::shared_ptr<const Result> lines;
    int64_t bytes;
};
std::list<KeptLines>& kept_results = *new std::list<KeptLines>;     // (under memo_mu)
constexpr int64_t kKeptLineBytes = int64_t(128) << 20;

int64_t lines_bytes(const Result& r) {
    int64_t points = 0, lists = int64_t(r.lines.size());
    for (const auto& l : r.lines) points += int64_t(l.size());
    int64_t b = points * int64_t(sizeof(Pt)) + lists * 24 + int64_t(r.heads.size() * sizeof(Head) + r.when.size() * 8);
    for (const auto* of : {&r.across, &r.speed})
        for (const auto& v : *of) b += int64_t(v.size()) * 8 + 24;
    return b + int64_t(r.dots ? r.dots->size() * sizeof(Pt) : 0);
}
}  // namespace

std::shared_ptr<const Result> kept_lines(const std::string& key) {
    std::lock_guard<std::mutex> lk(memo_mu);
    const auto it = std::find_if(kept_results.begin(), kept_results.end(), [&](const KeptLines& k) { return k.key == key; });
    if (it == kept_results.end()) return nullptr;
    kept_results.splice(kept_results.end(), kept_results, it);
    return it->lines;
}

void keep_lines(const std::string& key, std::shared_ptr<const Result> lines) {
    if (!lines) return;
    const int64_t bytes = lines_bytes(*lines);
    std::lock_guard<std::mutex> lk(memo_mu);
    kept_results.remove_if([&](const KeptLines& k) { return k.key == key; });
    if (bytes > kKeptLineBytes) return;
    kept_results.push_back({key, std::move(lines), bytes});
    int64_t all = 0;
    for (const auto& k : kept_results) all += k.bytes;
    for (; all > kKeptLineBytes; kept_results.pop_front()) all -= kept_results.front().bytes;
}

namespace {
int64_t held_locked() {
    int64_t b = 0;
    for (const auto& k : kept_results) b += k.bytes;
    for (const auto& [k, g] : memo) b += g->owned_bytes();   // (what the app held: a mapped grid's pages are the file's)
    return b;
}
}  // namespace

int64_t flow_grids_held() {
    std::lock_guard<std::mutex> lk(memo_mu);
    return held_locked() + particle_rows_held();
}

int64_t drop_flow_grids() {
    std::lock_guard<std::mutex> lk(memo_mu);
    const int64_t b = held_locked();
    free_later(kept_results, memo);
    return b + drop_particle_rows();
}

std::string flow_why(const OutputSet* o, bool across) {
    if (!o) return "no output shown";
    const FieldFile* ff = o->file("velocity");
    if (!ff || ff->ncomp != o->dim) return "this output has no velocity grid";
    if (!o->box) return "the box size of this output is unknown";
    if (across && !o->redshift) return "the redshift of this output is unknown";
    return "";
}

namespace {
std::shared_ptr<const FlowGrid> read_flow_grid(const std::shared_ptr<const OutputSet>& o, const Source& s,
                                               const std::string& path, const struct stat& st, const FieldFile* den,
                                               bool mass, const std::vector<int64_t>& shape, float fac, bool periodic,
                                               double a_grid, Progress* prog);

// a flow grid's fastest speed in the user cache: the file it is kept in ('' without a velocity file) ...
std::string vmax_file(const std::shared_ptr<const OutputSet>& o, const Source& s) {
    const std::string path = s.src->file("velocity")->path;
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return "";
    const std::string k = path + "|" + std::to_string(int64_t(st.st_size)) + "|" + std::to_string(mtime_ns(st)) + "|" +
                          std::to_string(s.src->n / s.f) + (settings().mass_weighted ? "|mass" : "") + "|" +
                          std::to_string(o->velocity_factor("velocity"));
    return cache_dir() + "/vmax/" + sha1_hex(k.data(), k.size()).substr(0, 20) + ".txt";
}
// ... read from there, and written there (and held here: a cache that cannot be written is no reason to read a grid
// whole at each request)
std::map<std::string, double>& vmax_held = *new std::map<std::string, double>;     // (under memo_mu)
std::optional<double> kept_vmax(const std::string& file) {
    if (file.empty()) return std::nullopt;
    std::ifstream f(file);
    double v = 0;
    if (f >> v && std::isfinite(v) && v >= 0) return v;
    std::lock_guard<std::mutex> lk(memo_mu);
    const auto at = vmax_held.find(file);
    return at == vmax_held.end() ? std::nullopt : std::optional<double>(at->second);
}
void keep_vmax(const std::string& file, double v) {
    if (file.empty() || !std::isfinite(v)) return;
    {
        std::lock_guard<std::mutex> lk(memo_mu);
        vmax_held[file] = v;
    }
    std::error_code ec;
    fs::create_directories(fs::path(file).parent_path(), ec);
    const std::string tmp = file + "." + std::to_string(::getpid()) + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        f.precision(17);
        f << v << "\n";
    }
    fs::rename(tmp, file, ec);
    if (ec) fs::remove(tmp, ec);
}
}  // namespace

std::shared_ptr<const FlowGrid> flow_grid(const std::shared_ptr<const OutputSet>& o, Progress* prog, int64_t at_most) {
    const std::string why = flow_why(o.get());
    if (!why.empty()) throw std::invalid_argument(why);
    const Source s = flow_source(o, at_most);
    const std::string path = s.src->file("velocity")->path;
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) throw cannot_read(base_name(path));
    const int64_t m = s.src->n / s.f;
    const std::optional<double> z = o->redshift;
    const FieldFile* den = s.src->file("density");
    if (den && den->ncomp != 1) den = nullptr;
    // the density goes with the averaged grid (by mass) and with a small grid at its own cells (seeds by mass); a large
    // grid at its own cells (a flow resolution above the default) leaves it: its seeds come from the quick grid
    if (den && s.f == 1 && m > settings().flow_n) den = nullptr;
    const bool mass = settings().mass_weighted && den != nullptr && s.f > 1;
    const MemoKey key{path, int64_t(st.st_size), mtime_ns(st), m, z, settings().mass_weighted};
    {
        std::lock_guard<std::mutex> lk(memo_mu);
        // (never a grid whose disk stopped answering: it may be back)
        memo.remove_if([](const auto& e) { return e.second->lost(); });
        for (auto it = memo.begin(); it != memo.end(); ++it)
            if (it->first == key) {
                auto hit = it->second;
                memo.splice(memo.end(), memo, it);
                return hit;
            }
        // files held open that were written again, replaced or deleted since: let go, their disk space given back
        memo.remove_if([](const auto& e) {
            struct stat now{};
            return e.second->owned_bytes() == 0 &&
                   (::stat(e.first.path.c_str(), &now) != 0 || int64_t(now.st_size) != e.first.size ||
                    mtime_ns(now) != e.first.mtime);
        });
    }
    const int d = o->dim;
    std::vector<int64_t> shape(size_t(d), m);
    shape.push_back(d);
    const float fac = float(o->velocity_factor("velocity"));
    const bool periodic = o->wraps();
    const double a_grid = z ? 1.0 / (1.0 + *z) : 1.0;
    std::shared_ptr<const FlowGrid> grid;
    // a large grid at its own cells: the lines pass through a small part of its file, and only that part is read, once
    // its fastest speed is known (that takes every cell: the file read whole here, the first time)
    if (flow_in_place(o, at_most)) {
        const std::string kept = vmax_file(o, s);
        const std::optional<double> vmax = kept_vmax(kept);
        const int64_t bytes = int64_t(st.st_size);
        std::shared_ptr<const CubeBytes> mv;
        if (vmax) {
            mv = unread_grid(path, bytes);
        } else {
            LoadProgress lp;
            lp.cancel_too = stop_of(prog);
            mv = mapped_grid(path, bytes, &lp);
            check(prog);
        }
        if (auto reader = mv ? BlockReader::open(path, bytes) : nullptr) {
            grid = std::make_shared<const FlowGrid>(std::move(mv), fac, nullptr, d, m, o->lo(), o->length(), a_grid,
                                                    periodic, z, s.words, std::move(reader), vmax);
            grid->read_through = !vmax;
            grid->file = base_name(path);
            if (!vmax && !grid->lost()) keep_vmax(kept, grid->vmax);
        }
    }
    // a grid at its own cells off float32 files (a small grid; a large one that is not to be read in parts): used where
    // it lies -- mapped, or the cube cache's whole file -- rather than copied (a 1024^3 velocity grid is 12.9 GB)
    if (!grid && s.f == 1 && s.src->bytes == 4) {
        int64_t cells = 1;
        for (int q = 0; q < d; q++) cells *= m;
        if (int64_t(st.st_size) == cells * d * 4) {
            LoadProgress lp;
            lp.cancel_too = stop_of(prog);
            auto mv = mapped_grid(path, cells * d * 4, &lp);
            std::shared_ptr<const CubeBytes> mr;
            bool ok = bool(mv);
            struct stat ds{};
            // (a density file of another size is not this grid's: none, as read_blocks says)
            if (ok && den && ::stat(den->path.c_str(), &ds) == 0 && int64_t(ds.st_size) == cells * 4) {
                mr = mapped_grid(den->path, cells * 4, &lp);
                ok = bool(mr);
            }
            if (ok) {
                grid = std::make_shared<const FlowGrid>(std::move(mv), fac, std::move(mr), d, m, o->lo(),
                                                        o->length(), a_grid, periodic, z, s.words);
                grid->file = base_name(path);
            }
            check(prog);
        }
    }
    if (!grid) grid = read_flow_grid(o, s, path, st, den, mass, shape, fac, periodic, a_grid, prog);
    std::lock_guard<std::mutex> lk(memo_mu);
    memo.emplace_back(key, grid);
    const int64_t budget = flow_memo_bytes();
    auto total = [&] {
        int64_t t = 0;
        for (const auto& [k2, g] : memo) t += g->held_bytes();
        return t;
    };
    while (memo.size() > 1 && total() > budget) memo.pop_front();
    // (a grid read as the lines need it holds only its file open, and is made again in no time: the last few)
    int64_t open = std::count_if(memo.begin(), memo.end(), [](const auto& e) { return e.second->fetches(); });
    for (auto it = memo.begin(); open > 8 && it != memo.end();)
        if (it->second->fetches()) it = memo.erase(it), open--;
        else ++it;
    return grid;
}

// a z slice of a large grid lies in every row of its file: the file read through once (what the file cache can hold of
// it serves the next slices), the grid then used where it lies
static std::shared_ptr<const FlowGrid> whole_slice(const std::shared_ptr<const OutputSet>& o, const std::string& path,
                                                   Progress* prog, int64_t at_most) {
    const auto g = flow_grid(o, prog, at_most);
    if (!g->fetches() || g->read_through) return g;
    LoadProgress lp;
    lp.cancel_too = stop_of(prog);
    g->read_through = bool(mapped_grid(path, g->nbytes(), &lp));
    return g;
}

std::shared_ptr<const FlowGrid> flow_slice(const std::shared_ptr<const OutputSet>& o, int axis, double position,
                                           Progress* prog, int64_t at_most) {
    const std::string why = flow_why(o.get());
    if (!why.empty()) throw std::invalid_argument(why);
    if (o->dim != 3 || axis < 0 || axis > 2 || !flow_in_place(o, at_most)) return flow_grid(o, prog, at_most);
    const Source s = flow_source(o, at_most);
    const FieldFile& ff = *s.src->file("velocity");
    const int64_t m = s.src->n, one = m * m * 3;
    // (the grid's frame, as flow_grid makes it: which two planes of cells the slice lies between)
    auto g = std::make_shared<FlowGrid>(std::vector<float>(size_t(2 * one)), float(o->velocity_factor("velocity")), axis,
                                        m, o->lo(), o->length(), o->redshift ? 1.0 / (1.0 + *o->redshift) : 1.0,
                                        o->wraps(), o->redshift, s.words);
    int64_t cell[2];
    axis_cells(*g, axis, position, cell);
    for (int c = 0; c < 2; c++) {
        check(prog);
        if (c == 1 && cell[1] == cell[0]) {                  // (the edge of an open box)
            std::copy_n(g->v.begin(), one, g->v.begin() + one);
            break;
        }
        const auto plane = quick_plane(*s.src, ff, axis, cell[c]);
        if (!plane) return whole_slice(o, ff.path, prog, at_most);
        const double* from = plane->data();
        float* to = g->v.data() + c * one;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < one; i++) to[i] = float(from[i]);      // (as the file holds them)
    }
    return g;
}

namespace {
// the flow grid read into memory: block means off the files (kept in the user cache when averaged from a large grid),
// or the grid's own cells copied (no mapping, or float64)
std::shared_ptr<const FlowGrid> read_flow_grid(const std::shared_ptr<const OutputSet>& o, const Source& s,
                                               const std::string& path, const struct stat& st, const FieldFile* den,
                                               bool mass, const std::vector<int64_t>& shape, float fac, bool periodic,
                                               double a_grid, Progress* prog) {
    const int d = o->dim;
    const int64_t m = s.src->n / s.f;
    const std::optional<double> z = o->redshift;
    Blocks blk;
    const bool keep = s.src == o && s.f > 1 && int64_t(st.st_size) >= settings().cache_min_bytes;
    std::string cp, cp_rho;
    if (keep) {
        // the volume means have cache files of their own; the mass-weighted grid and the density keep their own
        std::error_code ec;
        const std::string resolved = fs::weakly_canonical(path, ec).generic_string();
        const std::string k = (ec ? path : resolved) + "|" + std::to_string(int64_t(st.st_size)) + "|" +
                              std::to_string(mtime_ns(st)) + "|" + std::to_string(m) + (mass ? "|mass" : "");
        const std::string stem = cache_dir() + "/" + base_name(path) + "." + std::to_string(m) + "." +
                                 sha1_hex(k.data(), k.size()).substr(0, 16);
        cp = stem + ".npy";
        if (den) cp_rho = stem + ".rho.npy";
        if (!load_npy_f4(cp, shape, blk.v)) blk.v.clear();
        if (!cp_rho.empty() && !load_npy_f4(cp_rho, std::vector<int64_t>(shape.begin(), shape.end() - 1), blk.rho))
            blk.v.clear();
        if (!blk.v.empty()) {                       // used now: the cache's size cap lets go of others first
            std::error_code ec;
            const auto now = fs::file_time_type::clock::now();
            fs::last_write_time(cp, now, ec);
            if (!cp_rho.empty()) fs::last_write_time(cp_rho, now, ec);
        }
    }
    if (blk.v.empty()) {
        blk = read_blocks(*s.src, s.f, prog, den, mass);
        auto save = [](const std::string& to, const std::vector<int64_t>& sh, const std::vector<float>& x) {
            std::error_code ec;
            fs::create_directories(fs::path(to).parent_path(), ec);
            const std::string tmp = to + "." + std::to_string(::getpid()) + ".tmp";
            {
                std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
                if (f) save_npy_f4(f, sh, x);
            }
            fs::rename(tmp, to, ec);
            if (ec) fs::remove(tmp, ec);
        };
        if (!cp.empty()) save(cp, shape, blk.v);
        if (!cp_rho.empty() && !blk.rho.empty()) save(cp_rho, std::vector<int64_t>(shape.begin(), shape.end() - 1), blk.rho);
        if (!cp.empty()) prune_flow_cache({cp, cp_rho});
    }
    std::vector<float> v = std::move(blk.v);
    for (float& x : v) x = x * fac;
    std::string words = s.words;
    if (s.f > 1) {
        const std::string f = std::to_string(s.f), ms = std::to_string(m);
        words += d == 3 ? ", " + f + "³-averaged to " + ms + "³" : ", " + f + "²-averaged to " + ms + "²";
        if (settings().mass_weighted) words += mass ? " by mass" : " by volume (no density grid)";
    }
    return std::make_shared<const FlowGrid>(std::move(v), d, m, o->lo(), o->length(), a_grid, periodic, z, words,
                                            std::move(blk.rho));
}
}  // namespace

double flow_vmax(const std::shared_ptr<const OutputSet>& o, Progress* prog, int64_t at_most) {
    const std::string file = vmax_file(o, flow_source(o, at_most));
    if (const auto v = kept_vmax(file)) return *v;
    const double v = flow_grid(o, prog, at_most)->vmax;
    keep_vmax(file, v);
    return v;
}

// ---------------------------------------------------------------------- the snapshots of one simulation
Outputs series(const std::shared_ptr<const OutputSet>& o, const Outputs& outputs) {
    if (!flow_why(o.get(), true).empty()) return {};
    const std::string est = o->estimator_label();
    using Score = std::tuple<bool, bool, bool, bool, std::string>;
    std::map<double, std::pair<Score, std::shared_ptr<const OutputSet>>> best;
    Outputs all{o};
    for (const auto& b : outputs)
        if (b != o) all.push_back(b);
    const auto olo = o->lo(), olen = o->length();
    for (const auto& b : all) {
        if (!flow_why(b.get(), true).empty() || b->dim != o->dim || b->sim != o->sim || !allclose(b->lo(), olo) ||
            !allclose(b->length(), olen))
            continue;
        const double zk = py_round(*b->redshift, 4);
        const Score score{b->root != o->root, b->prefix != o->prefix, b->estimator_label() != est, b->n != o->n,
                          b->root};
        auto it = best.find(zk);
        if (it == best.end() || score < it->second.first) best[zk] = {score, b};
    }
    Outputs out;
    for (auto it = best.rbegin(); it != best.rend(); ++it) out.push_back(it->second.second);
    return out;
}

std::string series_gap(const std::shared_ptr<const OutputSet>& o, const Outputs& outputs) {
    const std::string why = flow_why(o.get(), true);
    if (!why.empty()) return why;
    if (series(o, outputs).size() > 1) return "";
    const std::string sim = o->sim;
    Outputs others;
    for (const auto& b : outputs)
        if (b->root != o->root && b->sim == sim && (!b->redshift || std::fabs(*b->redshift - *o->redshift) > 1e-4))
            others.push_back(b);
    if (others.empty()) return "no grids at another redshift";
    std::vector<std::pair<std::string, std::set<std::string>>> lacks;
    for (const auto& b : others) {
        std::string r;
        const std::string w = flow_why(b.get(), true);
        const std::string tail = "no velocity grid";
        if (w.size() >= tail.size() && w.compare(w.size() - tail.size(), std::string::npos, tail) == 0) {
            r = tail;
        } else if (!b->redshift) {
            r = "no redshift";
        } else if (!b->box) {
            r = "no box size";
        } else {
            r = "another box";
        }
        const std::string where = b->redshift ? at_redshift(*b->redshift) : b->prefix;
        auto it = std::find_if(lacks.begin(), lacks.end(), [&](const auto& p) { return p.first == r; });
        if (it == lacks.end()) {
            lacks.push_back({r, {}});
            it = lacks.end() - 1;
        }
        it->second.insert(where);
    }
    std::string parts;
    for (const auto& [r, ws] : lacks) {
        std::vector<std::string> w(ws.begin(), ws.end());
        std::sort(w.begin(), w.end(), [](const std::string& a, const std::string& b) {
            return a.size() != b.size() ? a.size() < b.size() : a < b;
        });
        std::string joined;
        for (size_t i = 0; i < w.size(); i++) joined += (i ? ", " : "") + w[i];
        parts += (parts.empty() ? "" : "; ") + joined + ": " + r;
    }
    return "no other snapshot can be used (" + parts + ")";
}

Outputs between(const Outputs& chain, double z0, double z1) {
    const double lo = std::min(z0, z1), hi = std::max(z0, z1);
    Outputs out;
    for (const auto& b : chain)
        if (lo - 1e-6 <= *b->redshift && *b->redshift <= hi + 1e-6) out.push_back(b);
    return out;
}

// ---------------------------------------------------------------------- the time-dependent flow
Flow::Flow(std::vector<std::shared_ptr<const FlowGrid>> g, const theory::Cosmo& c) : grids(std::move(g)) {
    std::stable_sort(grids.begin(), grids.end(), [](const auto& x, const auto& y) { return x->a < y->a; });
    for (const auto& gr : grids) {
        a.push_back(gr->a);
        k.push_back(1.0 / (gr->a * gr->a * hubble_rate(gr->a, c)));
        vmax.push_back(gr->vmax);
    }
    d = grids[0]->d;
    lo = grids[0]->lo;
    length = grids[0]->length;
    periodic = true;
    hmin = std::numeric_limits<double>::infinity();
    for (const auto& gr : grids) {
        periodic = periodic && gr->periodic;
        double hm = gr->h[0];
        for (int q = 1; q < gr->d; q++) hm = std::min(hm, gr->h[q]);
        hmin = std::min(hmin, hm);
    }
}

Flow::Flow(const std::vector<std::shared_ptr<const OutputSet>>& outs, const std::vector<double>& vm, int64_t at_most,
           const theory::Cosmo& c, std::function<std::shared_ptr<const FlowGrid>(const std::shared_ptr<const OutputSet>&)> load)
    : load_(std::move(load)) {
    std::vector<size_t> order(outs.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    auto a_of = [&](size_t i) { return 1.0 / (1.0 + *outs[i]->redshift); };
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return a_of(x) < a_of(y); });
    periodic = true;
    hmin = std::numeric_limits<double>::infinity();
    for (size_t i : order) {
        const auto& o = outs[i];
        outs_.push_back(o);
        a.push_back(a_of(i));
        k.push_back(1.0 / (a.back() * a.back() * hubble_rate(a.back(), c)));
        vmax.push_back(vm[i]);
        const int64_t m = flow_level(o->n, at_most);
        const auto len = o->length();
        for (int q = 0; q < o->dim; q++) hmin = std::min(hmin, len[size_t(q)] / double(m));
        periodic = periodic && o->wraps();
    }
    grids.assign(outs_.size(), nullptr);
    const auto& o0 = *outs_[0];
    d = o0.dim;
    const auto l0 = o0.lo(), n0 = o0.length();
    for (int q = 0; q < d; q++) lo[size_t(q)] = l0[size_t(q)], length[size_t(q)] = n0[size_t(q)];
}

namespace {
// a mapped grid whose disk stopped answering read zeros: the lines are not to be trusted
void check_lost(const FlowGrid* g) {
    if (g && g->lost()) throw std::runtime_error("the disk with " + g->file + " stopped answering: is it unplugged?");
}
void check_lost(const std::shared_ptr<const FlowGrid>& g) { check_lost(g.get()); }
}  // namespace

void Flow::ensure(double a0, double a1) const {
    if (!load_) return;
    for (const auto& g : grids) check_lost(g);
    const int64_t n = int64_t(outs_.size());
    const int64_t j = n < 2 ? 0 : std::clamp<int64_t>(search_right(a, 0.5 * (a0 + a1)) - 1, 0, n - 2);
    for (int64_t i = 0; i < n; i++)
        if (i != j && i != j + 1) grids[size_t(i)].reset();
    for (int64_t i = j; i <= std::min(j + 1, n - 1); i++)
        if (!grids[size_t(i)]) grids[size_t(i)] = load_(outs_[size_t(i)]);
}

std::vector<double> Flow::rate(const std::vector<double>& x, double at) const {
    if (grids.size() == 1) {
        auto s = grids[0]->sample(x);
        for (double& v : s) v = k[0] * v;
        return s;
    }
    const int64_t n = int64_t(grids.size());
    const int64_t j = std::clamp<int64_t>(search_right(a, at) - 1, 0, n - 2);
    const double w = std::clamp((at - a[j]) / (a[j + 1] - a[j]), 0.0, 1.0);
    std::vector<double> out(x.size(), 0.0);
    bool first = true;
    if (w < 1.0) {
        const auto s = grids[j]->sample(x);
        const double c = (1.0 - w) * k[j];
        for (size_t i = 0; i < s.size(); i++) out[i] = c * s[i];
        first = false;
    }
    if (w > 0.0) {
        const auto s = grids[j + 1]->sample(x);
        const double c = w * k[j + 1];
        for (size_t i = 0; i < s.size(); i++) out[i] = (first ? 0.0 : out[i]) + c * s[i];
    }
    return out;
}

std::vector<double> Flow::steps(double a0, double a1) const {
    const double lo_a = std::min(a0, a1), hi_a = std::max(a0, a1);
    std::vector<double> kn{lo_a, hi_a};
    for (double x : a)
        if (x > lo_a && x < hi_a) kn.push_back(x);
    kn = unique_sorted(kn);
    std::vector<std::pair<double, double>> parts;
    std::vector<int64_t> counts;
    const int64_t n = int64_t(grids.size());
    for (size_t i = 0; i + 1 < kn.size(); i++) {
        const double s = kn[i], e = kn[i + 1];
        const int64_t j = std::clamp<int64_t>(search_right(a, 0.5 * (s + e)) - 1, 0, n - 1);
        double fastest = k[j] * vmax[size_t(j)];
        if (j + 1 < n) {
            const double f2 = k[j + 1] * vmax[size_t(j + 1)];
            if (f2 > fastest) fastest = f2;
        }
        counts.push_back(fastest > 0 ? std::max<int64_t>(1, int64_t(std::ceil((e - s) * fastest / (kCFL * hmin)))) : 1);
        parts.push_back({s, e});
    }
    int64_t total = 0;
    for (int64_t c : counts) total += c;
    if (total > kMaxSteps)
        for (auto& c : counts) c = std::max<int64_t>(1, int64_t(double(c * kMaxSteps) / double(total)));
    std::vector<double> out{lo_a};
    for (size_t i = 0; i < parts.size(); i++) {
        const auto l = linspace(parts[i].first, parts[i].second, counts[i] + 1);
        out.insert(out.end(), l.begin() + 1, l.end());
    }
    if (!(a1 >= a0)) std::reverse(out.begin(), out.end());
    return out;
}

std::vector<double> Flow::advance(const std::vector<double>& x, double from, double to,
                                  std::vector<char>* alive, const std::atomic<bool>* cancel,
                                  std::vector<double>* rate0) const {
    ensure(from, to);
    const double da = to - from, h = 0.5 * da;
    // rate() at one point: the grids either side of the time and their weights
    struct At {
        const FlowGrid *g0 = nullptr, *g1 = nullptr;
        double c0 = 0, c1 = 0;
        void operator()(const double* p, int d, double* out) const {
            double v[3];
            if (g0) {
                g0->sample_one(p, v);
                for (int q = 0; q < d; q++) out[q] = c0 * v[q];
            } else {
                for (int q = 0; q < d; q++) out[q] = 0.0;
            }
            if (g1) {
                g1->sample_one(p, v);
                for (int q = 0; q < d; q++) out[q] = out[q] + c1 * v[q];
            }
        }
    };
    auto rate_at = [&](double t) {
        At r;
        const int64_t n = int64_t(grids.size());
        if (n == 1) {
            r.g0 = grids[0].get(), r.c0 = k[0];
            return r;
        }
        const int64_t j = std::clamp<int64_t>(search_right(a, t) - 1, 0, n - 2);
        const double w = std::clamp((t - a[size_t(j)]) / (a[size_t(j + 1)] - a[size_t(j)]), 0.0, 1.0);
        if (w < 1.0) r.g0 = grids[size_t(j)].get(), r.c0 = (1.0 - w) * k[size_t(j)];
        if (w > 0.0) r.g1 = grids[size_t(j + 1)].get(), r.c1 = w * k[size_t(j + 1)];
        return r;
    };
    const At first = rate_at(from), middle = rate_at(from + 0.5 * da);
    std::vector<double> nx(x.size());
    const int64_t points = int64_t(x.size()) / d;
    // (grids read as the lines need them: the cells round all the points first, then those round the points half way)
    auto prepare = [&](const At& r, const std::vector<double>& at) {
        for (const FlowGrid* g : {r.g0, r.g1}) {
            if (!g || !g->fetches()) continue;
            g->prepare(at.data(), points, cancel);
            if (cancel && cancel->load()) throw Cancelled();
            check_lost(g);                          // (before its pages are touched)
        }
    };
    auto fetches = [](const At& r) { return (r.g0 && r.g0->fetches()) || (r.g1 && r.g1->fetches()); };
    const bool two = fetches(first) || fetches(middle);
    if (rate0) rate0->resize(x.size());
    double* const r0 = rate0 ? rate0->data() : nullptr;
    auto keep = [three = d == 3](double* to, const double* v) {       // (a loop here becomes a call, for every point)
        to[0] = v[0], to[1] = v[1];
        if (three) to[2] = v[2];
    };
    std::vector<double> half(two ? x.size() : 0);
    if (two) {
        prepare(first, x);
#pragma omp parallel for schedule(static) if (points >= 128)
        for (int64_t p = 0; p < points; p++) {
            const double* xp = x.data() + p * d;
            double k1[3];
            first(xp, d, k1);
            for (int q = 0; q < d; q++) half[size_t(p * d + q)] = xp[q] + h * k1[q];
            if (r0) keep(r0 + p * d, k1);
        }
        prepare(middle, half);
    }
#pragma omp parallel for schedule(static) if (points >= 128)
    for (int64_t p = 0; p < points; p++) {
        const double* xp = x.data() + p * d;
        double mid[3], k1[3], k2[3];
        if (two) {
            for (int q = 0; q < d; q++) mid[q] = half[size_t(p * d + q)];
        } else {
            first(xp, d, k1);
            for (int q = 0; q < d; q++) mid[q] = xp[q] + h * k1[q];
            if (r0) keep(r0 + p * d, k1);
        }
        middle(mid, d, k2);
        for (int q = 0; q < d; q++) nx[size_t(p * d + q)] = xp[q] + da * k2[q];
    }
    if (!periodic) {
        const int64_t kk = int64_t(x.size()) / d;
        for (int64_t p = 0; p < kk; p++) {
            bool out = false;
            for (int q = 0; q < d; q++) {
                const double v = nx[p * d + q];
                out = out || v < lo[q] || v > lo[q] + length[q];
            }
            if (alive) {
                out = out || !(*alive)[p];
                (*alive)[p] = (*alive)[p] && !out;
            }
            if (out)
                for (int q = 0; q < d; q++) nx[p * d + q] = x[p * d + q];
        }
    }
    return nx;
}

namespace {
// the speeds in km/s of rates dx/da at one time (k(a), which makes a velocity a rate, runs linearly between two
// snapshots, as the rate does)
std::vector<double> speeds_of(const Flow& flow, const std::vector<double>& rates, double at) {
    double k = flow.k[0];
    if (const int64_t n = int64_t(flow.a.size()); n > 1) {
        const size_t j = size_t(std::clamp<int64_t>(search_right(flow.a, at) - 1, 0, n - 2));
        const double w = std::clamp((at - flow.a[j]) / (flow.a[j + 1] - flow.a[j]), 0.0, 1.0);
        k = (1.0 - w) * flow.k[j] + w * flow.k[j + 1];
    }
    const int d = flow.d;
    const int64_t points = int64_t(rates.size()) / d;
    std::vector<double> speed(static_cast<size_t>(points));
#pragma omp parallel for schedule(static) if (points >= 4096)
    for (int64_t i = 0; i < points; i++) {
        double s2 = 0;
        for (int q = 0; q < d; q++) s2 += rates[i * d + q] * rates[i * d + q];
        speed[i] = std::sqrt(s2) / k;
    }
    return speed;
}

// rate() where the grids may be read only as they are needed
std::vector<double> rates_at(const Flow& flow, const std::vector<double>& x, double at, Progress* prog) {
    flow.ensure(at, at);
    const int64_t n = int64_t(flow.grids.size());
    const int64_t j = n < 2 ? 0 : std::clamp<int64_t>(search_right(flow.a, at) - 1, 0, n - 2);
    for (int64_t i = j; i <= std::min(j + 1, n - 1); i++) {
        if (n > 1 && (i == j ? at >= flow.a[j + 1] : at <= flow.a[j])) continue;       // (of no weight at this time)
        const auto& g = flow.grids[i];
        if (g && g->fetches()) g->prepare(x.data(), int64_t(x.size()) / flow.d, stop_of(prog));
    }
    check(prog);
    for (const auto& g : flow.grids) check_lost(g);
    return flow.rate(x, at);
}
}  // namespace

Paths path_lines(const Flow& flow, const std::vector<double>& seeds, double a_seed, double a_other, int keep,
                 Progress* prog) {
    const auto st = flow.steps(a_seed, a_other);
    const int64_t L = int64_t(st.size()), d = flow.d, k = int64_t(seeds.size()) / d;
    std::set<int64_t> rec;
    for (double v : linspace(0, double(L - 1), std::min<int64_t>(keep, L))) rec.insert(int64_t(std::nearbyint(v)));
    std::vector<double> x = seeds;
    std::vector<char> alive(size_t(k), 1);
    std::vector<std::vector<double>> out{x}, speed;
    std::vector<double> rates;
    Paths p;
    p.a = {st[0]};
    for (int64_t s = 0; s + 1 < L; s++) {
        check(prog);
        const bool kept = rec.count(s);
        x = flow.advance(x, st[s], st[s + 1], &alive, stop_of(prog), kept ? &rates : nullptr);
        if (kept) speed.push_back(speeds_of(flow, rates, st[s]));
        if (rec.count(s + 1)) out.push_back(x), p.a.push_back(st[s + 1]);
    }
    speed.push_back(speeds_of(flow, rates_at(flow, x, st[L - 1], prog), st[L - 1]));
    p.k = k;
    p.p = int64_t(out.size());
    p.d = int(d);
    p.x.resize(size_t(k * p.p * d));
    p.speed.resize(size_t(k));
    const bool fwd = a_other >= a_seed;
    if (!fwd) std::reverse(p.a.begin(), p.a.end());
#pragma omp parallel for schedule(static) if (k >= 512)
    for (int64_t i = 0; i < k; i++) {
        std::vector<double> own(static_cast<size_t>(p.p));
        for (int64_t t = 0; t < p.p; t++) {
            const int64_t from = fwd ? t : p.p - 1 - t;
            const auto& src = out[from];
            for (int64_t q = 0; q < d; q++) p.x[(i * p.p + t) * d + q] = src[i * d + q];
            own[t] = speed[from][i];
        }
        p.speed[i] = std::move(own);
    }
    return p;
}

Paths streak_lines(const Flow& flow, const std::vector<double>& seeds, double a_early, double a_late, int releases,
                   Progress* prog) {
    const auto rel = linspace(a_early, a_late, releases);
    auto st = flow.steps(a_early, a_late);
    st.insert(st.end(), rel.begin(), rel.end());
    st = unique_sorted(st);
    const int d = flow.d;
    const int64_t k = int64_t(seeds.size()) / d, R = int64_t(rel.size());
    std::vector<double> x(size_t(k * R * d));
    std::vector<double> born(size_t(k * R));
    for (int64_t i = 0; i < k; i++)
        for (int64_t r = 0; r < R; r++) {
            for (int q = 0; q < d; q++) x[(i * R + r) * d + q] = seeds[i * d + q];
            born[i * R + r] = rel[r];
        }
    std::vector<char> alive(size_t(k * R), 1);
    for (size_t s = 0; s + 1 < st.size(); s++) {
        check(prog);
        std::vector<int64_t> idx;
        for (int64_t i = 0; i < k * R; i++)
            if (born[i] <= st[s] + 1e-12) idx.push_back(i);
        if (idx.empty()) continue;
        std::vector<double> xm(idx.size() * d);
        std::vector<char> al(idx.size());
        for (size_t j = 0; j < idx.size(); j++) {
            for (int q = 0; q < d; q++) xm[j * d + q] = x[idx[j] * d + q];
            al[j] = alive[idx[j]];
        }
        const auto nx = flow.advance(xm, st[s], st[s + 1], &al, stop_of(prog));
        for (size_t j = 0; j < idx.size(); j++) {
            for (int q = 0; q < d; q++) x[idx[j] * d + q] = nx[j * d + q];
            alive[idx[j]] = al[j];
        }
    }
    Paths p;
    p.k = k;
    p.p = R;
    p.d = d;
    p.x.resize(x.size());
    for (int64_t i = 0; i < k; i++)
        for (int64_t r = 0; r < R; r++)
            for (int q = 0; q < d; q++) p.x[(i * R + r) * d + q] = x[(i * R + (R - 1 - r)) * d + q];
    p.a.assign(rel.rbegin(), rel.rend());
    const auto speed = speeds_of(flow, rates_at(flow, p.x, a_late, prog), a_late);      // (of the matter where it lies now)
    for (int64_t i = 0; i < k; i++) p.speed.emplace_back(speed.begin() + i * R, speed.begin() + (i + 1) * R);
    return p;
}

// ---------------------------------------------------------------------- the slice
std::vector<double> lift(const std::vector<Pt>& seeds, int d, int axis, std::array<int, 2> rest, double position) {
    std::vector<double> out(seeds.size() * d, 0.0);
    for (size_t i = 0; i < seeds.size(); i++) {
        out[i * d + rest[0]] = seeds[i][0];
        out[i * d + rest[1]] = seeds[i][1];
        if (d == 3) out[i * d + axis] = position;
    }
    return out;
}

namespace {

// The flow on the slice, point by point: in-plane velocity, the velocity across, the speed
struct SliceFlow {
    const FlowGrid& g;
    int axis;
    double position;
    std::array<int, 2> rest;
    std::array<double, 3> motion{0, 0, 0};                   // the frame's, km/s
    std::array<double, 4> at(Pt p) const {
        double x[3] = {0, 0, 0}, v[3] = {0, 0, 0};          // (lift() of one point)
        x[rest[0]] = p[0];
        x[rest[1]] = p[1];
        if (g.d == 3) x[axis] = position;
        g.sample_one(x, v);
        for (int q = 0; q < g.d; q++) v[q] -= motion[size_t(q)];
        double s2 = 0;
        for (int q = 0; q < g.d; q++) s2 += v[q] * v[q];
        return {v[rest[0]], v[rest[1]], g.d == 3 ? v[axis] : 0.0, std::sqrt(s2)};
    }
};

// Points of the lines in buckets of 'cell' Mpc: who is within r of a point
class PointHash {
public:
    PointHash(Pt lo, Pt hi, double cell) : lo_(lo), cell_(cell) {
        nx_ = std::max<int64_t>(1, int64_t(std::ceil((hi[0] - lo[0]) / cell)) + 1);
        ny_ = std::max<int64_t>(1, int64_t(std::ceil((hi[1] - lo[1]) / cell)) + 1);
        b_.resize(static_cast<size_t>(nx_ * ny_));
    }
    struct Entry {
        Pt p;
        int64_t line, t;
    };
    void add(const Entry& e) { b_[bucket(e.p)].push_back(e); }
    // the line's points, all of them: gone from their buckets
    void remove_line(int64_t line, const std::vector<const Line*>& points) {
        for (const Line* part : points)
            for (const Pt& p : *part) {
                auto& v = b_[bucket(p)];
                v.erase(std::remove_if(v.begin(), v.end(), [&](const Entry& e) { return e.line == line; }), v.end());
            }
    }
    // true when a point lies within r of p, other than the same line's points within 'lag' steps of t
    bool near(Pt p, double r, int64_t line, int64_t t, int64_t lag) const {
        const int64_t span = int64_t(std::ceil(r / cell_));
        const int64_t cx = ix(p[0], 0), cy = ix(p[1], 1);
        const double r2 = r * r;
        for (int64_t x = std::max<int64_t>(0, cx - span); x <= std::min(nx_ - 1, cx + span); x++)
            for (int64_t y = std::max<int64_t>(0, cy - span); y <= std::min(ny_ - 1, cy + span); y++)
                for (const Entry& e : b_[size_t(x * ny_ + y)]) {
                    if (e.line == line && std::llabs(e.t - t) <= lag) continue;
                    const double dx = e.p[0] - p[0], dy = e.p[1] - p[1];
                    if (dx * dx + dy * dy < r2) return true;
                }
        return false;
    }
private:
    int64_t ix(double v, int k) const {
        const int64_t i = int64_t(std::floor((v - lo_[k]) / cell_));
        return std::clamp<int64_t>(i, 0, (k ? ny_ : nx_) - 1);
    }
    size_t bucket(Pt p) const { return size_t(ix(p[0], 0) * ny_ + ix(p[1], 1)); }
    Pt lo_;
    double cell_;
    int64_t nx_, ny_;
    std::vector<std::vector<Entry>> b_;
};

// How far apart the streamlines are at a point, over their mean distance: by the mass there (even_streamlines), 1
// everywhere without a density
class Spacing {
public:
    Spacing(const FlowGrid* g, int axis, double position, std::array<int, 2> rest, Pt lo, Pt hi, double dsep)
        : lo_(lo), hi_(hi) {
        if (!g || !g->has_rho()) return;
        for (int q = 0; q < 2; q++) n_[q] = std::clamp<int64_t>(int64_t(std::ceil(4 * (hi[q] - lo[q]) / dsep)), 4, 1024);
        std::vector<Pt> cells;
        for (int64_t i = 0; i < n_[0]; i++)
            for (int64_t j = 0; j < n_[1]; j++)
                cells.push_back({lo[0] + (i + 0.5) * (hi[0] - lo[0]) / n_[0], lo[1] + (j + 0.5) * (hi[1] - lo[1]) / n_[1]});
        std::vector<double> rho = g->sample_rho(lift(cells, g->d, axis, rest, position));
        for (double& r : rho) r = std::isfinite(r) ? std::max(r, 0.0) : 0.0;
        for (int q = 0; q < 2; q++) smooth(rho, q, 0.5 * dsep / ((hi[q] - lo[q]) / n_[q]));
        double mean = 0;
        for (double r : rho) mean += r / double(rho.size());
        if (!(mean > 0)) return;
        for (double& r : rho) r = r > 0 ? std::clamp(1.0 / std::sqrt(r / mean), kSpacing[0], kSpacing[1]) : kSpacing[1];
        const auto [low, high] = std::minmax_element(rho.begin(), rho.end());
        if (*high - *low < 1e-6) return;                 // (one density: the even lines, not a rounding's)
        least = *low;
        f_ = std::move(rho);
    }
    double least = 1;
    double at(Pt p) const {
        if (f_.empty()) return 1;
        int64_t c[2][2];
        double w[2];
        for (int q = 0; q < 2; q++) {
            const double u = std::clamp((p[q] - lo_[q]) / (hi_[q] - lo_[q]) * n_[q] - 0.5, 0.0, double(n_[q] - 1));
            c[q][0] = int64_t(u), c[q][1] = std::min(c[q][0] + 1, n_[q] - 1), w[q] = u - double(c[q][0]);
        }
        auto f = [&](int i, int j) { return f_[size_t(c[0][i] * n_[1] + c[1][j])]; };
        return (1 - w[0]) * ((1 - w[1]) * f(0, 0) + w[1] * f(0, 1)) + w[0] * ((1 - w[1]) * f(1, 0) + w[1] * f(1, 1));
    }

private:
    // a Gaussian of 'sigma' cells along one direction, over the cells there are at the window's edges
    void smooth(std::vector<double>& v, int along, double sigma) const {
        const int64_t r = int64_t(std::ceil(3 * sigma)), n = n_[along], rows = n_[1 - along];
        std::vector<double> kernel, line(static_cast<size_t>(n));
        for (int64_t i = -r; i <= r; i++) kernel.push_back(std::exp(-0.5 * double(i * i) / (sigma * sigma)));
        const int64_t step = along == 0 ? n_[1] : 1, next = along == 0 ? 1 : n_[1];
        for (int64_t k = 0; k < rows; k++) {
            double* x = v.data() + k * next;
            for (int64_t i = 0; i < n; i++) {
                double sum = 0, all = 0;
                for (int64_t j = std::max<int64_t>(0, i - r); j <= std::min(n - 1, i + r); j++) {
                    sum += kernel[size_t(j - i + r)] * x[j * step];
                    all += kernel[size_t(j - i + r)];
                }
                line[size_t(i)] = sum / all;
            }
            for (int64_t i = 0; i < n; i++) x[i * step] = line[size_t(i)];
        }
    }
    Pt lo_, hi_;
    std::array<int64_t, 2> n_{};
    std::vector<double> f_;
};

}  // namespace

Streamlines even_streamlines(const FlowGrid& g, int axis, double position, std::array<int, 2> rest, Pt lo, Pt hi,
                             int count, const FlowGrid* dense, const std::array<double, 3>& motion,
                             const std::function<bool(Pt)>& within, double apart) {
    Streamlines out;
    const SliceFlow fl{g, axis, position, rest, motion};
    const double W = hi[0] - lo[0], H = hi[1] - lo[1];
    if (!(W > 0 && H > 0) || count < 1) return out;
    const double mean_sep = apart > 0 ? apart : W / count;
    const Spacing spacing(dense, axis, position, rest, lo, hi, mean_sep);
    auto sep = [&](Pt p) { return mean_sep * spacing.at(p); };
    const double h = std::min(mean_sep * spacing.least / 10.0, 0.5 * std::min(g.h[rest[0]], g.h[rest[1]]));
    const int64_t max_steps = std::min<int64_t>(50000, int64_t(4.0 * (W + H) / h) + 10);
    // the speed that counts as stalled: a thousandth of the window's typical in-plane speed
    std::vector<double> speeds;
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) {
            const auto v = fl.at({lo[0] + (i + 0.5) * W / 32, lo[1] + (j + 0.5) * H / 32});
            speeds.push_back(std::hypot(v[0], v[1]));
        }
    std::sort(speeds.begin(), speeds.end());
    const double vref = speeds[speeds.size() * 95 / 100];
    if (!(vref > 0)) return out;
    const double stall = 1e-3 * vref;
    auto inside = [&](Pt p) { return p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1] && (!within || within(p)); };
    auto dir = [&](Pt p, bool& ok) -> Pt {
        const auto v = fl.at(p);
        const double s = std::hypot(v[0], v[1]);
        ok = std::isfinite(s) && s > stall;
        return ok ? Pt{v[0] / s, v[1] / s} : Pt{0, 0};
    };
    PointHash hash(lo, hi, 0.5 * mean_sep);
    std::vector<Line> lines;
    int64_t next_id = 0;
    // one line from a seed, or none (too short); its points go into the hash
    auto grow = [&](Pt seed) -> bool {
        check(nullptr);
        const int64_t id = next_id++;
        Line fwd{seed}, bwd;
        hash.add({seed, id, 0});
        double length = 0;
        for (int sgn : {1, -1}) {
            Line& part = sgn > 0 ? fwd : bwd;
            Pt p = seed;
            const double hs = sgn * h;
            for (int64_t t = 1; t <= max_steps; t++) {
                bool o1, o2, o3, o4;
                const Pt k1 = dir(p, o1);
                const Pt k2 = dir({p[0] + 0.5 * hs * k1[0], p[1] + 0.5 * hs * k1[1]}, o2);
                const Pt k3 = dir({p[0] + 0.5 * hs * k2[0], p[1] + 0.5 * hs * k2[1]}, o3);
                const Pt k4 = dir({p[0] + hs * k3[0], p[1] + hs * k3[1]}, o4);
                if (!(o1 && o2 && o3 && o4)) break;
                const Pt q{p[0] + hs / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                           p[1] + hs / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])};
                const double dsep = sep(q);
                if (!inside(q) || hash.near(q, 0.5 * dsep, id, sgn * t, int64_t(std::ceil(2.0 * dsep / h)))) break;
                part.push_back(q);
                hash.add({q, id, sgn * t});
                length += std::hypot(q[0] - p[0], q[1] - p[1]);
                p = q;
            }
        }
        if (length < sep(seed)) {
            hash.remove_line(id, {&fwd, &bwd});
            return false;
        }
        Line ln(bwd.rbegin(), bwd.rend());
        ln.insert(ln.end(), fwd.begin(), fwd.end());
        lines.push_back(std::move(ln));
        return true;
    };
    auto seed_ok = [&](Pt p) {
        bool ok;
        dir(p, ok);
        return ok && inside(p) && !hash.near(p, sep(p), -1, 0, 0);
    };
    // seeds d_sep to either side of each line, line after line; then a lattice for what they cannot reach
    size_t done = 0;
    auto spread = [&] {
        while (done < lines.size()) {
            const Line ln = lines[done++];
            const int64_t stride = std::max<int64_t>(1, int64_t(0.5 * mean_sep * spacing.least / h));
            for (size_t i = 0; i + 1 < ln.size(); i += size_t(stride)) {
                const double tx = ln[i + 1][0] - ln[i][0], ty = ln[i + 1][1] - ln[i][1];
                const double tl = std::hypot(tx, ty);
                if (!(tl > 0)) continue;
                for (int side : {1, -1}) {
                    auto beside = [&](double dsep) {
                        return Pt{ln[i][0] - side * dsep * ty / tl, ln[i][1] + side * dsep * tx / tl};
                    };
                    const double dsep = sep(ln[i]), there = sep(beside(dsep));
                    const Pt c = beside(std::max(dsep, there));       // (as far as the lines are apart there)
                    if (seed_ok(c)) grow(c);
                }
            }
        }
    };
    const Pt centre{lo[0] + 0.5 * W, lo[1] + 0.5 * H};
    if (seed_ok(centre)) grow(centre);
    spread();
    const int n = std::max(2, count);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            const Pt c{lo[0] + (i + 0.5) * W / n, lo[1] + (j + 0.5) * H / n};
            if (seed_ok(c) && grow(c)) spread();
        }
    for (auto& ln : lines) {
        std::vector<double> ac, sp;
        for (const Pt& p : ln) {
            const auto v = fl.at(p);
            ac.push_back(v[2]);
            sp.push_back(v[3]);
        }
        out.across.push_back(std::move(ac));
        out.speed.push_back(std::move(sp));
    }
    out.lines = std::move(lines);
    return out;
}

std::vector<Pt> mass_seed_points(const FlowGrid& g, int axis, double position, std::array<int, 2> rest, Pt lo, Pt hi,
                                 int count, uint64_t rng_seed) {
    if (!g.has_rho() || count < 1) return seed_points(lo, hi, count, rng_seed);
    const int64_t L = 4 * int64_t(count);
    const double cw = (hi[0] - lo[0]) / double(L), ch = (hi[1] - lo[1]) / double(L);
    std::vector<Pt> cells;
    for (int64_t i = 0; i < L; i++)
        for (int64_t j = 0; j < L; j++) cells.push_back({lo[0] + (i + 0.5) * cw, lo[1] + (j + 0.5) * ch});
    const auto rho = g.sample_rho(lift(cells, g.d, axis, rest, position));
    std::vector<double> cdf(cells.size());
    double acc = 0;
    for (size_t i = 0; i < cells.size(); i++) cdf[i] = (acc += std::isfinite(rho[i]) ? std::max(rho[i], 0.0) : 0.0);
    if (!(acc > 0)) return seed_points(lo, hi, count, rng_seed);
    NumpyRng rng(rng_seed);
    const int64_t N = int64_t(count) * count;
    std::vector<Pt> out;
    for (int64_t k = 0; k < N; k++) {
        const double u = (double(k) + rng.next_double()) / double(N) * acc;
        const size_t c = std::min(cells.size() - 1, size_t(std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin()));
        const double jx = rng.next_double() - 0.5, jy = rng.next_double() - 0.5;
        out.push_back({cells[c][0] + jx * cw, cells[c][1] + jy * ch});
    }
    return out;
}

std::vector<Pt> seed_points(Pt lo, Pt hi, int count, uint64_t rng_seed) {
    NumpyRng rng(rng_seed);
    const int64_t c = count;
    std::vector<double> jit(size_t(2 * c * c));
    for (auto& j : jit) j = rng.uniform(-0.25, 0.25) / double(c);
    std::vector<double> t(static_cast<size_t>(c));
    for (int64_t i = 0; i < c; i++) t[i] = (double(i) + 0.5) / double(c);
    std::vector<Pt> out(size_t(c * c));
    for (int64_t i = 0; i < c; i++)
        for (int64_t j = 0; j < c; j++) {
            out[i * c + j] = {lo[0] + (t[i] + jit[i * c + j]) * (hi[0] - lo[0]),
                              lo[1] + (t[j] + jit[c * c + i * c + j]) * (hi[1] - lo[1])};
        }
    return out;
}

Head head(const Line& line) {
    std::vector<double> len(line.size() - 1);
    int64_t last = -1;
    for (size_t i = 0; i + 1 < line.size(); i++) {
        len[i] = std::hypot(line[i + 1][0] - line[i][0], line[i + 1][1] - line[i][1]);
        if (len[i] > 0) last = int64_t(i);
    }
    double dx = 0, dy = 0;
    if (last >= 0) {
        dx = line[last + 1][0] - line[last][0];
        dy = line[last + 1][1] - line[last][1];
    }
    return {line.back()[0], line.back()[1], dx, dy, pairwise_sum<double>(len.data(), int64_t(len.size()))};
}

// ---------------------------------------------------------------------- the particles' own paths
namespace {
// splitmix64's finaliser: the particles' sample order (a hash of the ID, the same on every machine)
uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
std::string file_name(const std::string& p) { return p.substr(p.find_last_of('/') + 1); }
double wrap_mod(double x, double L) {          // x into [0, L)
    const double r = std::fmod(x, L);
    return r < 0 ? r + L : r;
}
struct PFile {
    h5::Id file, pos, ids, vel;
    std::optional<RawColumn> raw_pos, raw_ids, raw_vel;    // the same, in one piece in the file: read side by side
    int64_t n = 0;
    double box = 0;                            // the file's own BoxSize (its coordinates' unit)
    explicit PFile(const std::string& path) {
        file = h5::open_file(path);
        box = h5::attr_doubles(h5::open_group(file, "Header"), "BoxSize").at(0);
        pos = h5::open_dataset(file, "PartType1/Coordinates");
        ids = h5::open_dataset(file, "PartType1/ParticleIDs");
        if (h5::exists(file, "PartType1/Velocities")) vel = h5::open_dataset(file, "PartType1/Velocities");
        n = int64_t(h5::shape_of(ids).rows());
        if (!(box > 0)) throw std::runtime_error(base_name(path) + ": no box size in its header");
        for (const hid_t d : {hid_t(pos), vel.ok() ? hid_t(vel) : hid_t(pos)}) {
            const auto sh = h5::shape_of(d);
            if (sh.dims.size() != 2 || sh.dims[1] != 3 || int64_t(sh.dims[0]) != n)
                throw std::runtime_error(base_name(path) + ": its particle data cannot be read");
        }
        raw_pos = RawColumn::of(pos, path, false);
        raw_ids = RawColumn::of(ids, path, true);
        if (vel.ok()) raw_vel = RawColumn::of(vel, path, false);
    }
    bool has_vel() const { return vel.ok(); }
    void read_ids(int64_t r0, int64_t m, uint64_t* out) const {
        if (raw_ids) raw_ids->read(r0, m, out);
        else h5::read_rows(ids, hsize_t(r0), hsize_t(m), H5T_NATIVE_UINT64, out);
    }
    void read_pos(int64_t r0, int64_t m, double* out) const {
        if (raw_pos) raw_pos->read(r0, m, out);
        else h5::read_rows(pos, hsize_t(r0), hsize_t(m), H5T_NATIVE_DOUBLE, out);
    }
    // the listed rows (rising)
    static void rows_of(const std::optional<RawColumn>& raw, hid_t dset, const std::vector<int64_t>& rows, double* out) {
        if (raw) {
            raw->read(rows, out);
            return;
        }
        std::vector<hsize_t> list(rows.begin(), rows.end());
        h5::read_row_list(dset, list, H5T_NATIVE_DOUBLE, out);
    }
};
constexpr int64_t kRowsAlone = 4096;         // so few rows are looked at sooner by one thread
struct Picked {
    uint64_t key, id;
    int64_t row;
    std::array<double, 3> x;                  // Mpc, shifted into the window
};
}  // namespace

std::string particles_why(const OutputSet& o) {
    const auto f = o.snapshot_file();
    if (!f) return "no snapshot file beside the grids";
    try {
        h5::quiet();
        const h5::Id file = h5::open_file(*f);
        if (!h5::exists(file, "PartType1/Coordinates") || !h5::exists(file, "PartType1/ParticleIDs"))
            return file_name(*f) + " has no dark-matter positions and IDs";
    } catch (const std::exception&) {
        return file_name(*f) + " cannot be read";
    }
    return "";
}

Paths particle_paths(const OutputSet& shown, const std::vector<ParticleSnap>& snaps, const theory::Cosmo& c, int axis,
                     std::array<int, 2> rest, double position, double half_width, std::array<double, 2> lo,
                     std::array<double, 2> hi, int count, Progress* prog, int64_t chunk, bool uniform) {
    if (shown.dim != 3) throw std::invalid_argument("particle paths need a 3D output");
    if (snaps.size() < 2) throw std::invalid_argument("particle paths need the snapshot files of both redshifts");
    if (chunk <= 0) chunk = std::max<int64_t>(1, settings().particle_chunk);
    // the box the particles are in: the output's own, of a window the simulation's
    const double whole_box = shown.wraps() ? 0.0 : simulation_box(shown);
    const std::vector<double> blo = shown.wraps() ? shown.lo() : std::vector<double>(3, 0.0),
                              blen = shown.wraps() ? shown.length() : std::vector<double>(3, whole_box);
    const double a_shown = shown.redshift ? 1.0 / (1.0 + *shown.redshift) : 1.0;
    size_t at = 0;                             // the snapshot shown: the one nearest in a
    for (size_t i = 0; i < snaps.size(); i++)
        if (std::fabs(snaps[i].a - a_shown) < std::fabs(snaps[at].a - a_shown)) at = i;
    if (!(half_width > 0)) half_width = 0.5 * shown.cell(axis);
    const size_t want = size_t(std::max(1, count) * std::max(1, count));

    // 1. the particles on the slice at the snapshot shown: the 'want' smallest keys among those inside. The keys are a
    // bijection of the unique IDs, so the set does not depend on the order looked at: each thread keeps its own heap
    // over its share of a chunk, merged at the end, and the next chunk is read while this one is looked at.
    // 'uniform': the smallest key in each of the window's count x count parts instead (a list with a place for each)
    say(prog, "finding the particles on the slice");
    std::vector<Picked> heap;                  // a max-heap on key
    auto cmp = [](const Picked& a, const Picked& b) { return a.key < b.key; };
    const int64_t side = std::max(1, count);
    auto part_of = [&](const std::array<double, 3>& x) {
        int64_t c[2];
        for (size_t j = 0; j < 2; j++)
            c[j] = std::clamp<int64_t>(int64_t((x[size_t(rest[j])] - lo[j]) / (hi[j] - lo[j]) * double(side)), 0, side - 1);
        return size_t(c[0] * side + c[1]);
    };
    auto keep = [&](std::vector<Picked>& h, const Picked& p) {
        if (uniform) {
            if (h.empty()) h.assign(want, Picked{0, 0, -1, {}});
            Picked& in = h[part_of(p.x)];
            if (in.row < 0 || p.key < in.key) in = p;
        } else if (h.size() < want) {
            h.push_back(p);
            std::push_heap(h.begin(), h.end(), cmp);
        } else if (p.key < h.front().key) {
            std::pop_heap(h.begin(), h.end(), cmp);
            h.back() = p;
            std::push_heap(h.begin(), h.end(), cmp);
        }
    };
    // a particle's place in the window from its position in the file, if it is on the slice there
    const double L = blen[size_t(axis)];
    auto on_slice = [&](const double* p, double box, std::array<double, 3>& x) {
        const size_t A = size_t(axis);
        x[A] = blo[A] + wrap_mod(p[A] / box, 1.0) * blen[A];
        const double off = wrap_mod(x[A] - position + 0.5 * L, L) - 0.5 * L;
        if (std::fabs(off) > half_width) return false;
        for (int j = 0; j < 2; j++) {
            const size_t q = size_t(rest[size_t(j)]);
            const double v = lo[size_t(j)] + wrap_mod(blo[q] + wrap_mod(p[q] / box, 1.0) * blen[q] - lo[size_t(j)], blen[q]);
            if (v > hi[size_t(j)]) return false;
            x[q] = v;
        }
        x[A] = position + off;
        return true;
    };
    begin_rows_request();
    const std::string read_as = rows_identity(snaps[at].file);
    const PFile pf(snaps[at].file);
    const auto slabs = pf.raw_pos && pf.raw_ids ? kept_slab_rows(snaps[at].file, axis, [&] { check(prog); }) : nullptr;
    const double edges = double(SlabRows::kSlabs) / L;          // slabs per Mpc
    const int64_t s0 = int64_t(std::floor((position - half_width - blo[size_t(axis)]) * edges - 1e-9 * SlabRows::kSlabs)),
                  s1 = int64_t(std::floor((position + half_width - blo[size_t(axis)]) * edges + 1e-9 * SlabRows::kSlabs));
    double share = 1;                          // the window's part of a slab
    for (int j = 0; j < 2; j++) share *= std::clamp((hi[size_t(j)] - lo[size_t(j)]) / blen[size_t(rest[size_t(j)])], 0.0, 1.0);
    const double cost = double(settings().row_cost), whole = double(pf.n) * 32;    // (its place and ID: 32 bytes at most)
    bool picked = false;
    const int64_t few = uniform ? pf.n : int64_t(want);     // (uniform: an empty part of the window takes them all)
    if (slabs && slabs->rows_to_read(s0, s1, few, share) * cost < whole) {
        // the rows of the thin slabs the slice lies in, known since an earlier slice: each slab's particles in the
        // order of their keys until 'want' of them are in the window (uniform: one in each of its parts)
        const int S = SlabRows::kSlabs;
        int64_t read = 0;
        picked = true;
        for (int64_t s = s0; s <= std::min(s1, s0 + S - 1) && picked; s++) {
            const int slab = int(((s % S) + S) % S);
            int64_t done = slabs->begin(slab), batch = std::max<int64_t>(4096, int64_t(want));
            const int64_t end = slabs->end(slab);
            std::vector<char> filled(uniform ? want : 0, 0);
            for (size_t got = 0; done < end && got < want; batch *= 2) {
                check(prog);
                const int64_t m = std::min(batch, end - done);
                if (double(read += m) * cost > 2 * whole) {     // (far fewer in the window than it looked like: every
                    picked = false;                             // particle in order is sooner done)
                    heap.clear();
                    break;
                }
                std::vector<int64_t> rows(static_cast<size_t>(m));
                for (int64_t i = 0; i < m; i++) rows[size_t(i)] = slabs->row(done + i);
                done += m;
                std::vector<double> xyz(static_cast<size_t>(m) * 3);
                pf.raw_pos->read(rows, xyz.data());
                std::vector<int64_t> in;
                std::vector<std::array<double, 3>> at_x;
                for (int64_t i = 0; i < m; i++) {
                    std::array<double, 3> x;
                    if (!on_slice(&xyz[size_t(i) * 3], pf.box, x)) continue;
                    in.push_back(rows[size_t(i)]);
                    at_x.push_back(x);
                }
                std::vector<uint64_t> id(in.size());
                pf.raw_ids->read(in, id.data());
                for (size_t i = 0; i < in.size(); i++) keep(heap, Picked{mix64(id[i]), id[i], in[i], at_x[i]});
                if (!uniform) got += in.size();
                else
                    for (const auto& x : at_x) got += !std::exchange(filled[part_of(x)], 1);
            }
        }
    }
    if (!picked) {
        struct Chunk {
            std::vector<uint64_t> id;
            std::vector<double> xyz;
            int64_t r0 = 0, m = 0;
        };
        auto read = [&pf](Chunk& c, int64_t r0, int64_t m) {
            c.r0 = r0;
            c.m = m;
            c.id.resize(size_t(m));
            c.xyz.resize(size_t(m) * 3);
            pf.read_ids(r0, m, c.id.data());
            pf.read_pos(r0, m, c.xyz.data());
        };
        std::shared_ptr<SlabParts> parts;             // every particle's slab and key, for the slices after this one
        if (pf.raw_pos && pf.raw_ids && !slabs) parts = SlabParts::make(pf.n);
        const int nt = std::max(1, omp_get_max_threads());
        std::vector<std::vector<Picked>> heaps(static_cast<size_t>(nt));
        Chunk cur, next;
        if (pf.n > 0) read(cur, 0, std::min(chunk, pf.n));
        while (cur.m > 0) {
            check(prog);
            const int64_t r1 = cur.r0 + cur.m;
            std::thread ahead;
            std::exception_ptr failed;
            if (r1 < pf.n)
                ahead = std::thread([&] {
                    try {
                        read(next, r1, std::min(chunk, pf.n - r1));
                    } catch (...) {
                        failed = std::current_exception();
                    }
                });
            const Chunk& c = cur;
            const bool many = c.m > kRowsAlone;
#pragma omp parallel num_threads(nt) if (many)
            {
                std::vector<Picked>& h = heaps[size_t(omp_get_thread_num())];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < c.m; i++) {
                    if (parts) {
                        parts->slab[c.r0 + i] = uint16_t(SlabRows::slab_of(wrap_mod(c.xyz[size_t(i) * 3 + size_t(axis)] / pf.box, 1.0)));
                        parts->key[c.r0 + i] = mix64(c.id[size_t(i)]);
                    }
                    std::array<double, 3> x;
                    if (on_slice(&c.xyz[size_t(i) * 3], pf.box, x))
                        keep(h, Picked{mix64(c.id[size_t(i)]), c.id[size_t(i)], c.r0 + i, x});
                }
            }
            if (ahead.joinable()) ahead.join();
            if (failed) std::rethrow_exception(failed);
            if (r1 >= pf.n) break;
            std::swap(cur, next);
        }
        for (const auto& h : heaps)
            for (const Picked& p : h)
                if (p.row >= 0) keep(heap, p);
        if (parts) keep_slab_rows(snaps[at].file, read_as, axis, std::move(parts));
    }
    if (uniform) std::erase_if(heap, [](const Picked& p) { return p.row < 0; });      // (parts without a particle)
    if (heap.empty()) throw std::invalid_argument("no particles on this slice");
    std::sort(heap.begin(), heap.end(), [](const Picked& a, const Picked& b) { return a.id < b.id; });
    const size_t k = heap.size();
    std::vector<uint64_t> ids(k);
    for (size_t i = 0; i < k; i++) ids[i] = heap[i].id;

    // 2. each snapshot: the rows of those IDs, their positions (fractions of the box) and velocities (km/s, peculiar)
    const size_t S = snaps.size();
    std::vector<double> fr(S * k * 3, std::nan("")), vp(S * k * 3, 0.0);
    std::vector<char> found(S * k, 0), has_v(S, 0);
    for (size_t s = 0; s < S; s++) {
        say(prog, "following the particles (" + std::to_string(s + 1) + " of " + std::to_string(S) + ")");
        const std::string read_as = rows_identity(snaps[s].file);
        const PFile pf(snaps[s].file);
        std::vector<int64_t> rows(k, -1);
        // the rows known since an earlier slice, with the IDs there looked at once more
        auto from_table = [&](const IdRows& t) {
            std::vector<int64_t> r;
            std::vector<uint64_t> want_id;
            for (size_t i = 0; i < k; i++) {
                rows[i] = t.row(ids[i]);
                if (rows[i] >= 0) r.push_back(rows[i]), want_id.push_back(ids[i]);
            }
            std::vector<uint64_t> is(r.size());
            if (pf.raw_ids) pf.raw_ids->read(r, is.data());
            return !pf.raw_ids || is == want_id;
        };
        const auto table_kept = s == at ? nullptr : kept_id_rows(snaps[s].file);
        if (s == at) {
            for (size_t i = 0; i < k; i++) rows[i] = heap[i].row;
        } else if (!table_kept || !from_table(*table_kept)) {
            std::fill(rows.begin(), rows.end(), int64_t(-1));
            // the next chunk of IDs read while this one is looked up; every ID's row noted for the slices after this one
            std::shared_ptr<IdRows> table = IdRows::make(snaps[s].file, pf.n);
            std::vector<uint64_t> id, id_next;
            if (pf.n > 0) {
                id.resize(size_t(std::min(chunk, pf.n)));
                pf.read_ids(0, int64_t(id.size()), id.data());
            }
            for (int64_t r0 = 0; r0 < pf.n; r0 += chunk) {
                check(prog);
                const int64_t m = std::min(chunk, pf.n - r0), r1 = r0 + m;
                std::thread ahead;
                std::exception_ptr failed;
                if (r1 < pf.n)
                    ahead = std::thread([&] {
                        try {
                            id_next.resize(size_t(std::min(chunk, pf.n - r1)));
                            pf.read_ids(r1, int64_t(id_next.size()), id_next.data());
                        } catch (...) {
                            failed = std::current_exception();
                        }
                    });
                if (table && !table->put(id.data(), r0, m)) {
                    table.reset();                          // (IDs far above the particle count: looked up one by one)
                    note_ids_too_large(snaps[s].file);
                }
                // (the IDs are unique: each slot of rows is written by one row at most)
#pragma omp parallel for schedule(static) if (m > kRowsAlone)
                for (int64_t i = 0; i < m; i++) {
                    const auto it = std::lower_bound(ids.begin(), ids.end(), id[size_t(i)]);
                    if (it != ids.end() && *it == id[size_t(i)]) rows[size_t(it - ids.begin())] = r0 + i;
                }
                if (ahead.joinable()) ahead.join();
                if (failed) std::rethrow_exception(failed);
                std::swap(id, id_next);
            }
            if (table) keep_id_rows(snaps[s].file, read_as, std::move(table));
        }
        has_v[s] = pf.has_vel();
        const double sa = std::sqrt(snaps[s].a);
        // the found rows in file order, read in one selection per dataset (each chunk once; a read per particle before:
        // seconds at 256 a side)
        std::vector<size_t> byrow;
        for (size_t i = 0; i < k; i++)
            if (rows[i] >= 0) byrow.push_back(i);
        std::sort(byrow.begin(), byrow.end(), [&](size_t x, size_t y) { return rows[x] < rows[y]; });
        std::vector<int64_t> rlist(byrow.size());
        for (size_t j = 0; j < byrow.size(); j++) rlist[j] = rows[byrow[j]];
        std::vector<double> xs(rlist.size() * 3), vs(rlist.size() * 3, 0.0);
        PFile::rows_of(pf.raw_pos, pf.pos, rlist, xs.data());
        if (has_v[s]) PFile::rows_of(pf.raw_vel, pf.vel, rlist, vs.data());
        for (size_t j = 0; j < byrow.size(); j++) {
            const size_t i = byrow[j];
            const double* x = &xs[j * 3];
            const double* v = &vs[j * 3];
            for (int q = 0; q < 3; q++) {
                fr[(s * k + i) * 3 + size_t(q)] = wrap_mod(x[q] / pf.box, 1.0);
                vp[(s * k + i) * 3 + size_t(q)] = v[q] * sa;          // TNG stores sqrt(a) times the peculiar velocity
            }
            found[s * k + i] = 1;
        }
    }

    // 3. per particle: its knots in a (unwrapped across the periodic box from the snapshot shown outwards), the cubic
    // Hermite curve through them
    std::vector<size_t> order(S);
    for (size_t s = 0; s < S; s++) order[s] = s;
    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return snaps[x].a < snaps[y].a; });
    const double a_lo = snaps[order.front()].a, a_hi = snaps[order.back()].a;
    const int P = kPathPoints;
    std::vector<double> samples(static_cast<size_t>(P));
    for (int t = 0; t < P; t++) samples[size_t(t)] = a_lo + (a_hi - a_lo) * t / (P - 1);
    std::vector<double> kms;                   // km/s of a rate dx/da of 1 at each: a^2 H
    for (double a : samples) kms.push_back(a * a * hubble_rate(a, c));
    Paths out;
    out.d = 3;
    out.p = P;
    out.a = samples;
    for (size_t i = 0; i < k; i++) {
        bool all = true;
        for (size_t s = 0; s < S; s++) all = all && found[s * k + i];
        if (!all) continue;                    // (a particle missing from a snapshot: none in a TNG dark-matter run)
        std::vector<std::array<double, 3>> X(S), M(S);
        for (size_t j = 0; j < S; j++) {
            const size_t s = order[j];
            const double hr = hubble_rate(snaps[s].a, c);
            for (int q = 0; q < 3; q++) {
                X[j][size_t(q)] = blo[size_t(q)] + fr[(s * k + i) * 3 + size_t(q)] * blen[size_t(q)];
                M[j][size_t(q)] = vp[(s * k + i) * 3 + size_t(q)] / (snaps[s].a * snaps[s].a * hr);   // dx/da, Mpc
            }
        }
        size_t j0 = 0;
        while (order[j0] != at) j0++;
        X[j0] = heap[i].x;                     // the shown position as picked (in the window)
        for (size_t j = j0 + 1; j < S; j++)
            for (size_t q = 0; q < 3; q++) X[j][q] -= blen[q] * std::nearbyint((X[j][q] - X[j - 1][q]) / blen[q]);
        for (size_t j = j0; j-- > 0;)
            for (size_t q = 0; q < 3; q++) X[j][q] -= blen[q] * std::nearbyint((X[j][q] - X[j + 1][q]) / blen[q]);
        // a snapshot without velocities: the slope from its neighbours (finite differences)
        for (size_t j = 0; j < S; j++) {
            if (has_v[order[j]]) continue;
            const size_t l = j ? j - 1 : j, r = j + 1 < S ? j + 1 : j;
            const double da = snaps[order[r]].a - snaps[order[l]].a;
            for (size_t q = 0; q < 3; q++) M[j][q] = da > 0 ? (X[r][q] - X[l][q]) / da : 0.0;
        }
        size_t j = 0;
        std::vector<double> speed;
        speed.reserve(size_t(P));
        for (int t = 0; t < P; t++) {
            const double a = samples[size_t(t)];
            while (j + 2 < S && a > snaps[order[j + 1]].a) j++;
            const double a0 = snaps[order[j]].a, a1 = snaps[order[j + 1]].a, h = a1 - a0;
            const double u = h > 0 ? std::clamp((a - a0) / h, 0.0, 1.0) : 0.0;
            const double h00 = (1 + 2 * u) * (1 - u) * (1 - u), h10 = u * (1 - u) * (1 - u), h01 = u * u * (3 - 2 * u),
                         h11 = u * u * (u - 1);
            const double d0 = h > 0 ? 6 * u * (1 - u) / h : 0.0, d1 = (1 - u) * (1 - 3 * u), d2 = u * (3 * u - 2);
            double s2 = 0;                     // (dx/da)^2, the curve's own
            for (size_t q = 0; q < 3; q++) {
                out.x.push_back(h00 * X[j][q] + h10 * h * M[j][q] + h01 * X[j + 1][q] + h11 * h * M[j + 1][q]);
                const double v = d0 * (X[j + 1][q] - X[j][q]) + d1 * M[j][q] + d2 * M[j + 1][q];
                s2 += v * v;
            }
            speed.push_back(std::sqrt(s2) * kms[size_t(t)]);
        }
        out.speed.push_back(std::move(speed));
        out.k++;
    }
    return out;
}

namespace {

double median(std::vector<double> v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    for (double x : v)
        if (std::isnan(x)) return x;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

// The projected lines and heads of (k, P, d) positions
void project(const Paths& p, int axis, std::array<int, 2> rest, std::vector<Line>& lines, std::vector<Head>& heads) {
    (void)axis;
    for (int64_t i = 0; i < p.k; i++) {
        Line ln(size_t(p.p));
        for (int64_t t = 0; t < p.p; t++) {
            const double* x = p.x.data() + (i * p.p + t) * p.d;
            ln[t] = p.d == 3 ? Pt{x[rest[0]], x[rest[1]]} : Pt{x[0], x[1]};
        }
        lines.push_back(ln);
    }
    for (const auto& ln : lines)
        if (ln.size() >= 2) heads.push_back(head(ln));
}

}  // namespace

namespace {
// "256³": the flow grid's size for an output at a resolution
std::string level_words(const std::shared_ptr<const OutputSet>& o, int64_t at_most) {
    const int64_t m = flow_level(o->n, at_most);
    return std::to_string(m) + (o->dim == 3 ? "³" : "²");
}
// "z = 0.50 (2 of 4)"
std::string at_snapshot(const OutputSet& b, size_t i, size_t n) {
    return at_redshift(*b.redshift) + " (" + std::to_string(i) + " of " + std::to_string(n) + ")";
}
}  // namespace

namespace {
// the voids' motions found last, by the velocity's file and the void
class KeptMotions {
public:
    std::optional<std::array<double, 3>> get(const std::string& key) {
        std::lock_guard<std::mutex> l(m_);
        const auto it = of_.find(key);
        return it == of_.end() ? std::nullopt : std::optional(it->second);
    }
    void put(const std::string& key, const std::array<double, 3>& v) {
        std::lock_guard<std::mutex> l(m_);
        if (of_.size() >= 20000) of_.clear();
        of_[key] = v;
    }

private:
    std::mutex m_;
    std::map<std::string, std::array<double, 3>> of_;
};
KeptMotions& g_motions = *new KeptMotions;

std::vector<std::array<double, 3>> motions_read(const std::shared_ptr<const OutputSet>& o, const std::vector<Frame>& of, Progress* prog) {
    std::vector<std::array<double, 3>> all;
    const auto read = [&](const FlowGrid& g) {
        for (const Frame& f : of) check(prog), all.push_back(mean_motion(g, f.centre, f.radius));
        check_lost(&g);
        return all;
    };
    if (flow_in_place(o, o->n)) {
        const Source s = flow_source(o, o->n);
        const std::string path = s.src->file("velocity")->path;
        const int64_t bytes = s.src->n * s.src->n * s.src->n * 12;
        auto grid = o->dim == 3 ? unread_grid(path, bytes) : nullptr;
        if (auto reader = grid ? BlockReader::open(path, bytes) : nullptr) {
            const FlowGrid g(std::move(grid), float(o->velocity_factor("velocity")), nullptr, o->dim, s.src->n, o->lo(), o->length(),
                             1.0, o->wraps(), o->redshift, s.words, std::move(reader), 0.0);
            return read(g);
        }
    }
    return read(*flow_grid(o, prog));
}
}  // namespace

std::vector<std::array<double, 3>> frame_motions(const std::shared_ptr<const OutputSet>& o, const std::vector<Frame>& of, Progress* prog) {
    std::string file = o->root + "|" + std::to_string(o->n) + "|" + fmt_g(o->length()[0], 17) + "|" + fmt_g(o->velocity_factor("velocity"), 17);
    for (const std::string& f : source_files(*o, "velocity")) file += "|" + file_identity(f).value_or("");
    std::vector<std::string> keys;
    std::vector<std::optional<std::array<double, 3>>> found;
    std::vector<Frame> more;
    for (const Frame& f : of) {
        char b[120];
        std::snprintf(b, sizeof b, "|%.17g,%.17g,%.17g,%.17g", f.centre[0], f.centre[1], f.centre[2], f.radius);
        keys.push_back(file + b), found.push_back(g_motions.get(keys.back()));
        if (!found.back()) more.push_back(f);
    }
    const auto read = more.empty() ? std::vector<std::array<double, 3>>() : motions_read(o, more, prog);
    std::vector<std::array<double, 3>> all;
    for (size_t i = 0, k = 0; i < of.size(); i++) {
        all.push_back(found[i] ? *found[i] : read[k++]);
        if (!found[i]) g_motions.put(keys[i], all.back());
    }
    return all;
}

std::array<double, 3> frame_motion(const std::shared_ptr<const OutputSet>& o, const Frame& f, Progress* prog) {
    return frame_motions(o, {f}, prog).front();
}

Spheres::Spheres(std::vector<Sphere> of) {
    if (of.empty()) return;
    uint64_t h = 1469598103934665603ULL;             // (FNV-1a)
    for (const Sphere& s : of)
        for (const double v : {s.centre[0], s.centre[1], s.centre[2], s.radius}) h = (h ^ std::bit_cast<uint64_t>(v)) * 1099511628211ULL;
    key_ = std::to_string(of.size()) + ":" + std::to_string(h);
    of_ = std::make_shared<const std::vector<Sphere>>(std::move(of));
}

Spheres::Spheres(std::vector<Sphere> of, Own own) : Spheres(std::move(of)) {
    if (!of_ || !own.shapes) return;
    char b[64];
    std::snprintf(b, sizeof b, ":%p:%d", static_cast<const void*>(own.shapes->cells.get()), int(own.edge));
    key_ += b;
    own_ = std::make_shared<const Own>(std::move(own));
}

SliceVoids::SliceVoids(const Spheres& voids, const OutputSet& o, int axis, double position, std::array<int, 2> rest, Pt lo, Pt hi)
    : voids_(voids) {
    if (const Spheres::Own* own = voids.own()) {
        std::vector<bool> drawn(own->shapes->size());
        std::vector<size_t> of(drawn.size());
        for (size_t k = 0; k < own->rows.size(); k++) drawn[size_t(own->rows[k])] = true, of[size_t(own->rows[k])] = k;
        constexpr double kAcross = 1000;
        unit_ = std::max(hi[0] - lo[0], hi[1] - lo[1]) / kAcross, corner_ = {lo[0], hi[1]};
        pieces_ = shapes::cut(*own->shapes, own->edge, drawn, axis, position, rest, lo, hi, (hi[0] - lo[0]) / unit_, (hi[1] - lo[1]) / unit_);
        for (const auto& p : pieces_) {
            Cut c{.of = of[size_t(p.k)], .lo = hi, .hi = lo, .reach = std::sqrt(p.area / M_PI)};
            for (const auto& l : p.loops)
                for (const auto& q : l.at) {
                    const Pt x{corner_[0] + q[0] * unit_, corner_[1] - q[1] * unit_};
                    for (size_t a = 0; a < 2; a++) c.lo[a] = std::max(lo[a], std::min(c.lo[a], x[a])), c.hi[a] = std::min(hi[a], std::max(c.hi[a], x[a]));
                }
            cuts_.push_back(c);
        }
        return;
    }
    const auto box = o.length();
    const bool wraps = o.wraps();
    for (size_t k = 0; k < voids.size(); k++) {
        const Sphere& s = voids[k];
        double off = position - s.centre[size_t(axis)];
        if (wraps) off -= box[size_t(axis)] * std::round(off / box[size_t(axis)]);
        const double r2 = s.radius * s.radius;
        if (!(off * off < r2)) continue;
        const double reach = std::sqrt(r2 - off * off);
        for (int i = wraps ? -1 : 0; i <= (wraps ? 1 : 0); i++)
            for (int j = wraps ? -1 : 0; j <= (wraps ? 1 : 0); j++) {
                const Pt at{s.centre[size_t(rest[0])] + i * box[size_t(rest[0])], s.centre[size_t(rest[1])] + j * box[size_t(rest[1])]};
                Cut c{.of = k, .reach = reach, .at = at, .off2 = off * off, .r2 = r2};
                for (size_t a = 0; a < 2; a++) c.lo[a] = std::max(lo[a], at[a] - reach), c.hi[a] = std::min(hi[a], at[a] + reach);
                if (c.hi[0] > c.lo[0] && c.hi[1] > c.lo[1]) cuts_.push_back(c);
            }
    }
}

int SliceVoids::at(Pt p) const {
    int in = -1;
    double least = 1;
    for (size_t k = 0; k < cuts_.size(); k++) {
        const Cut& c = cuts_[k];
        if (!pieces_.empty()) {
            if (p[0] >= c.lo[0] && p[0] <= c.hi[0] && p[1] >= c.lo[1] && p[1] <= c.hi[1] &&
                shapes::inside(pieces_[k], (p[0] - corner_[0]) / unit_, (corner_[1] - p[1]) / unit_))
                return int(k);
            continue;
        }
        const double x = p[0] - c.at[0], y = p[1] - c.at[1], deep = (x * x + y * y + c.off2) / c.r2;
        if (deep < least) least = deep, in = int(k);
    }
    return in;
}

std::vector<Frame> SliceVoids::frames() const {
    std::vector<Frame> all;
    for (const Cut& c : cuts_) all.push_back({voids_[c.of].centre, 0.5 * voids_[c.of].radius});
    return all;
}

namespace {
constexpr int kLinesAcross = 4;                      // the fewest lines a side over a void

// the streamlines in each void the slice cuts, as far apart as over the whole window
Streamlines void_streamlines(const FlowGrid& g, const Request& q, const FlowGrid* dense) {
    const SliceVoids in(q.voids, *q.output, q.axis, q.position, q.rest, q.lo, q.hi);
    const auto motions = frame_motions(q.output, in.frames(), q.progress);
    const double apart = (q.hi[0] - q.lo[0]) / std::max(1, q.count);
    Streamlines all;
    for (size_t k = 0; k < in.cuts().size(); k++) {
        check(q.progress);
        const auto& c = in.cuts()[k];
        if (!(c.reach > 0)) continue;
        const double its = std::min(apart, 2 * c.reach / kLinesAcross);
        const double wide = std::max(c.hi[0] - c.lo[0], c.hi[1] - c.lo[1]);       // (the window may leave a strip of it)
        Streamlines one = even_streamlines(g, q.axis, q.position, q.rest, c.lo, c.hi, std::max(1, int(std::lround(wide / its))),
                                           dense, motions[k], [&in, k](Pt p) { return in.at(p) == int(k); }, its);
        std::move(one.lines.begin(), one.lines.end(), std::back_inserter(all.lines));
        std::move(one.across.begin(), one.across.end(), std::back_inserter(all.across));
        std::move(one.speed.begin(), one.speed.end(), std::back_inserter(all.speed));
    }
    return all;
}
}  // namespace

std::string own_seeding(const std::string& mode) { return mode == "path" || mode == "particles" ? "mass" : "area"; }

Result compute(const Request& req) {
    Result res;
    res.mode = req.mode;
    Progress* prog = req.progress;
    const auto& o = req.output;
    res.seeding = req.seeding.empty() ? own_seeding(req.mode) : req.seeding;
    const bool by_mass = res.seeding != "area";
    if (req.mode == "stream") {
        say(prog, "reading the velocity");
        const auto g = flow_slice(o, req.axis, req.position, prog, req.resolution);
        check(prog);
        // spread by mass: a grid at the cells' own size has no density, the quick grid's then
        const auto dense = !by_mass || g->has_rho() ? g : flow_grid(o, prog);
        if (!dense->has_rho()) res.seeding = "area";
        if (req.frame) res.motion = frame_motion(o, *req.frame, prog);
        res.own_frames = !req.voids.empty();
        Streamlines sl = res.own_frames ? void_streamlines(*g, req, by_mass ? dense.get() : nullptr)
                                        : even_streamlines(*g, req.axis, req.position, req.rest, req.lo, req.hi, req.count,
                                                           by_mass ? dense.get() : nullptr, res.motion.value_or(std::array<double, 3>{}));
        check_lost(g);
        check_lost(dense);
        res.lines = std::move(sl.lines);
        res.across = std::move(sl.across);
        res.speed = std::move(sl.speed);
        for (const auto& ln : res.lines) {
            std::vector<double> s{0.0};
            for (size_t i = 0; i + 1 < ln.size(); i++)
                s.push_back(s.back() + std::hypot(ln[i + 1][0] - ln[i][0], ln[i + 1][1] - ln[i][1]));
            if (s.back() <= 0) continue;
            const int64_t at = int64_t(std::lower_bound(s.begin(), s.end(), s.back() / 2.0) - s.begin());
            const int64_t j = std::clamp<int64_t>(at, 1, int64_t(ln.size()) - 1);
            res.heads.push_back({ln[j][0], ln[j][1], ln[j][0] - ln[j - 1][0], ln[j][1] - ln[j - 1][1], s.back()});
        }
        res.grids = {g->source};
        res.snapshots = 1;
        res.z = {o->redshift};
    } else {
        if (!req.other || !o->redshift || !req.other->redshift)
            throw std::invalid_argument("no grids at another redshift");
        const double z_now = *o->redshift, z_other = *req.other->redshift;
        const Outputs run = between(req.chain, z_now, z_other);
        if (run.size() < 2) throw std::invalid_argument("no grids at another redshift");
        const double a_now = 1.0 / (1.0 + z_now), a_other = 1.0 / (1.0 + z_other);
        const theory::FoundCosmo cosmo = cosmology(*o);
        res.note = cosmology_note(cosmo);
        Paths ends;
        if (req.mode == "particles") {
            // the snapshots' own particles: every snapshot between with a particle file (both ends must have one)
            std::vector<ParticleSnap> snaps;
            for (const auto& b : run) {
                const auto f = b->snapshot_file();
                const std::string why = particles_why(*b);
                const bool end = b == run.front() || b == run.back();
                if (f && why.empty()) snaps.push_back({*f, 1.0 / (1.0 + *b->redshift)});
                else if (end)
                    throw std::invalid_argument((why.empty() ? std::string("no snapshot file") : why) + " at z = " +
                                                fixed2(*b->redshift));
            }
            ends = particle_paths(*o, snaps, cosmo.c, req.axis, req.rest, req.position, req.half_width,
                                  req.lo, req.hi, req.count, prog, 0, !by_mass);
            for (const auto& sn : snaps) res.grids.push_back(file_name(sn.file));
            res.snapshots = int(snaps.size());
        } else {
            const int64_t N = req.resolution;
            const size_t ns = run.size();
            // every snapshot held at once while they fit in a third of the RAM; else two at a time, read as the
            // lines are carried (a 1024^3 velocity grid is 12.9 GB). A grid read only where the lines pass holds none
            int64_t all = 0, two = 0;
            std::vector<int64_t> each;
            for (const auto& b : run) each.push_back(flow_in_place(b, N) ? 0 : flow_grid_bytes(b, N)), all += each.back();
            std::sort(each.rbegin(), each.rend());
            two = each[0] + (each.size() > 1 ? each[1] : 0);
            double ram = physical_memory_bytes();
            if (!(ram > 0)) ram = double(int64_t(16) << 30);
            const double most = settings().hold_bytes > 0 ? double(settings().hold_bytes) : ram / 3;
            bool lazy = double(all) > most;
            if (lazy && double(two) > 0.6 * ram)
                throw std::invalid_argument("too little memory for " + level_words(o, N) + " (" + gb::memory(double(two)) +
                                            "): choose a coarser Flow resolution");
            std::vector<std::shared_ptr<const FlowGrid>> grids;
            std::unique_ptr<Flow> flow_p;
            std::shared_ptr<const FlowGrid> seed_grid;
            std::shared_ptr<const OutputSet> seed_out = run[0];
            for (const auto& b : run)
                if (std::fabs(1.0 / (1.0 + *b->redshift) - a_now) < std::fabs(1.0 / (1.0 + *seed_out->redshift) - a_now))
                    seed_out = b;
            if (!lazy) {
                double held = 0;
                for (size_t i = 0; i < ns && !lazy; i++) {
                    say(prog, "reading the velocity at " + at_snapshot(*run[i], i + 1, ns));
                    grids.push_back(flow_grid(run[i], prog, N));
                    grids.back()->forget();
                    held += double(grids.back()->held_bytes());
                    check(prog);
                    // (a grid that could not be used off its file after all: held in memory, too many of them)
                    lazy = held > most && held > double(all);
                }
                if (lazy) grids.clear();
            }
            if (!lazy) {
                flow_p = std::make_unique<Flow>(grids, cosmo.c);
                // the snapshot the seeds sit in: the one shown
                seed_grid = grids[0];
                for (const auto& g : grids)
                    if (std::fabs(g->a - a_now) < std::fabs(seed_grid->a - a_now)) seed_grid = g;
            } else {
                // every snapshot's fastest speed first (the steps need it; kept in the cache once known), the last
                // ones read the first the lines need
                std::vector<double> vm(ns, 0.0);
                std::vector<size_t> order(ns);
                for (size_t i = 0; i < ns; i++) order[i] = i;
                const bool fwd = a_other >= a_now;
                std::sort(order.begin(), order.end(), [&](size_t x, size_t y) {
                    const double ax = 1.0 / (1.0 + *run[x]->redshift), ay = 1.0 / (1.0 + *run[y]->redshift);
                    return fwd ? ax > ay : ax < ay;
                });
                for (size_t c = 0; c < ns; c++) {
                    const size_t i = order[c];
                    say(prog, "reading the velocity at " + at_snapshot(*run[i], c + 1, ns));
                    vm[i] = flow_vmax(run[i], prog, N);
                    check(prog);
                }
                auto count = std::make_shared<int>(0);
                flow_p = std::make_unique<Flow>(run, vm, N, cosmo.c,
                                                [prog, N, ns, count](const std::shared_ptr<const OutputSet>& b) {
                                                    say(prog, "following the flow: " + at_snapshot(*b, size_t(++*count), ns));
                                                    auto g = flow_grid(b, prog, N);
                                                    g->forget();
                                                    check(prog);
                                                    return g;
                                                });
            }
            const Flow& flow = *flow_p;
            // seeds by mass need the density; a grid at the cells' own size has none: the quick grid's then
            if (by_mass && (!seed_grid || !seed_grid->has_rho())) seed_grid = flow_grid(seed_out, prog);
            if (by_mass && !seed_grid->has_rho()) res.seeding = "area";
            if (!lazy) say(prog, "following the flow");
            const bool path = req.mode == "path";
            const int side = path ? req.count : std::max(3, (req.count + 1) / 2);
            const uint64_t rng = path ? 0 : 1;
            const auto seeds2 = by_mass ? mass_seed_points(*seed_grid, req.axis, req.position, req.rest, req.lo, req.hi, side, rng)
                                        : seed_points(req.lo, req.hi, side, rng);
            const auto from = lift(seeds2, flow.d, req.axis, req.rest, req.position);
            if (path) {
                ends = path_lines(flow, from, a_now, a_other, kPathPoints, prog);
            } else {
                ends = streak_lines(flow, from, std::min(a_now, a_other), std::max(a_now, a_other), kReleases, prog);
                res.dots = seeds2;
            }
            for (const auto& g : grids) check_lost(g);
            for (const auto& g : flow.grids) check_lost(g);
            check_lost(seed_grid);
            if (lazy)
                for (const auto& b : run) res.grids.push_back(level_words(b, N) + " of the " + std::to_string(b->n) +
                                                                (b->dim == 3 ? "³" : "²") + " grid, two held at a time");
            else
                for (const auto& g : grids) res.grids.push_back(g->source);
            res.snapshots = int(run.size());
        }
        project(ends, req.axis, req.rest, res.lines, res.heads);
        res.when = ends.a;
        res.speed = std::move(ends.speed);
        if (ends.d == 3) res.across.resize(size_t(ends.k));
#pragma omp parallel for schedule(static) if (ends.k >= 512)
        for (int64_t i = 0; i < int64_t(res.across.size()); i++) {
            std::vector<double> off(static_cast<size_t>(ends.p));
            for (int64_t t = 0; t < ends.p; t++) off[t] = ends.x[(i * ends.p + t) * 3 + req.axis] - req.position;
            res.across[i] = std::move(off);
        }
        res.z = {std::max(z_now, z_other), std::min(z_now, z_other)};
        res.z_other = z_other;
        std::vector<double> moved, out;
        for (int64_t i = 0; i < ends.k; i++) {
            const double* first = ends.x.data() + (i * ends.p) * ends.d;
            const double* last = ends.x.data() + (i * ends.p + ends.p - 1) * ends.d;
            double disp[3] = {0, 0, 0};
            for (int q = 0; q < ends.d; q++) disp[q] = last[q] - first[q];
            const double a0 = ends.d == 3 ? disp[req.rest[0]] : disp[0], a1 = ends.d == 3 ? disp[req.rest[1]] : disp[1];
            moved.push_back(std::sqrt(a0 * a0 + a1 * a1));
            if (ends.d == 3) out.push_back(std::fabs(disp[req.axis]));
        }
        res.moved = median(moved);
        res.out_of_plane = ends.d == 3 ? median(out) : 0.0;
    }
    return res;
}

// ---------------------------------------------------------------------- for the canvas
std::vector<Pt> to_fractions(const Line& pts, Pt lo, Pt hi) {
    std::vector<Pt> out(pts.size());
    for (size_t i = 0; i < pts.size(); i++)
        out[i] = {(pts[i][0] - lo[0]) / (hi[0] - lo[0]), 1.0 - (pts[i][1] - lo[1]) / (hi[1] - lo[1])};
    return out;
}

std::vector<Band> bands(const std::vector<Line>& lines, const std::string& mode, Pt lo, Pt hi, int n) {
    double a0 = 0.85, a1 = 0.85;
    if (mode == "path" || mode == "particles") {
        a0 = 0.2;
        a1 = 1.0;
    } else if (mode == "streak") {
        a0 = 1.0;
        a1 = 0.3;
    }
    std::vector<std::vector<std::array<Pt, 2>>> per(static_cast<size_t>(n));
    for (const auto& ln : lines) {
        if (ln.size() < 2) continue;
        const auto f = to_fractions(ln, lo, hi);
        const int64_t ns = int64_t(f.size()) - 1;
        for (int64_t i = 0; i < ns; i++) {
            const int64_t b = std::min<int64_t>(n - 1, (i * n) / ns);
            per[b].push_back({f[i], f[i + 1]});
        }
    }
    std::vector<Band> out;
    for (int i = 0; i < n; i++)
        if (!per[i].empty()) out.push_back({a0 + (a1 - a0) * (i + 0.5) / n, std::move(per[i])});
    return out;
}

std::vector<Head> head_fractions(const std::vector<Head>& heads, Pt lo, Pt hi) {
    const double s0 = hi[0] - lo[0], s1 = hi[1] - lo[1];
    std::vector<Head> out;
    for (const auto& [x, y, dx, dy, len] : heads) {
        if (dx == 0 && dy == 0) continue;
        out.push_back({(x - lo[0]) / s0, 1.0 - (y - lo[1]) / s1, dx / s0, -dy / s1, len / s0});
    }
    return out;
}

}  // namespace lamina::explore::flow
