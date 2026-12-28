// volume3d.py (and volume_gl.py's data side) in C++: see volume3d.h.
#include "volume3d.h"
#include "../machine_limits.h"

#include "meanfield.h"

#include "../posix_compat.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <cstdio>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "cancel.h"
#include "explore_slice.h"
#include "fieldset.h"
#include "free_later.h"
#include "numpy_ops.h"
#include "util.h"

namespace lamina::explore::vol {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
const std::array<std::array<int, 2>, 6> kTensorIJ{{{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}}};
constexpr int64_t kChunkCells = int64_t(1) << 20;
constexpr int64_t kSlopeSamples = 2000000;
constexpr int kBasinCells = 64;
constexpr int64_t kLinesAtOnce = 32;         // lines of a grid's row read at a time

bool is_gas_average(const std::string& n) { return n == "gas_temperature" || n == "gas_metallicity"; }
bool is_mass_field(const std::string& n) { return n == "dispersion" || n == "dispersion_tensor" || is_gas_average(n); }

std::string pass_of(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    if (!f) return "";
    const std::string base = std::filesystem::path(f->path).filename().generic_string();
    const std::string rest = base.size() > o.prefix.size() + 1 ? base.substr(o.prefix.size() + 1) : "";
    return rest.rfind("a_", 0) == 0 ? "a_" : "";
}

// numpy's reduceat over one segment: its first term plus the pairwise sum of the rest
inline double seg_sum(const double* a, int64_t n, int64_t stride = 1) {
    if (n <= 0) return 0.0;
    return a[0] + (n > 1 ? pairwise_sum<double, double>(a + stride, n - 1, stride) : 0.0);
}

// one row (a fine x-layer) of a grid file, widened to double: from the cube cache's copy, else read off the file
struct RowReader {
    std::string path;
    int bytes = 4;
    int64_t per = 0;                         // values a row (n * n * ncomp)
    std::shared_ptr<const CubeBytes> kept;
    int fd = -1;
    // a cube in memory (a computed field: choice 48)
    RowReader(std::shared_ptr<const std::vector<char>> mem, int b, int64_t per_row)
        : path("computed field"), bytes(b), per(per_row), kept(std::make_shared<const CubeBytes>(std::move(mem))) {}
    RowReader(const std::string& p, int b, int64_t per_row) : path(p), bytes(b), per(per_row), kept(kept_cube(p)) {
        if (!kept) {
            fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error(name() + " cannot be read");
        }
    }
    ~RowReader() {
        if (fd >= 0) ::close(fd);
    }
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;
    void read(int64_t row, std::vector<double>& out, std::vector<char>& buf) const {
        out.resize(static_cast<size_t>(per));
        widen(stored(row, 0, per, buf), per, out.data());
        check();
    }
    void widen(const char* src, int64_t count, double* out) const {
        if (bytes == 8) {
            std::memcpy(out, src, size_t(count * 8));
            return;
        }
        for (int64_t i = 0; i < count; i++) {
            float f;
            std::memcpy(&f, src + i * 4, 4);
            out[i] = f;
        }
    }
    // the cells of the row's lines i1 (axis 1), taken at i2 along them (nc components a cell, kept): only those lines are read
    void window(int64_t row, int64_t n, int nc, const std::vector<int64_t>& i1, const std::vector<int64_t>& i2,
                std::vector<double>& out, std::vector<double>& line, std::vector<char>& buf) const {
        out.resize(i1.size() * i2.size() * size_t(nc));
        line.resize(size_t(n * nc));
        double* to = out.data();
        for (size_t a = 0; a < i1.size();) {
            size_t b = a + 1;                    // the lines [a, b) follow each other in the file
            while (b < i1.size() && i1[b] == i1[b - 1] + 1 && b - a < size_t(kLinesAtOnce)) b++;
            const char* src = stored(row, i1[a] * n * nc, int64_t(b - a) * n * nc, buf);
            for (; a < b; a++, src += n * nc * bytes) {
                widen(src, n * nc, line.data());
                for (const int64_t c : i2)
                    for (int k = 0; k < nc; k++) *to++ = line[size_t(c * nc + k)];
            }
        }
        check();
    }
    // the bytes of 'count' of the row's values from 'first' on: the cube cache's own, or read into buf
    const char* stored(int64_t row, int64_t first, int64_t count, std::vector<char>& buf) const {
        const int64_t nb = count * bytes, off = (row * per + first) * bytes;
        const char* src;
        if (kept) {
            if (int64_t(kept->size()) < off + nb)
                throw std::runtime_error(name() + " is incomplete: make this grid again");
            src = kept->data() + off;
        } else {
            buf.resize(static_cast<size_t>(nb));
            int64_t got = 0;
            while (got < nb) {
                const ssize_t r = ::pread(fd, buf.data() + got, size_t(nb - got), off_t(off + got));
                if (r <= 0) break;
                got += r;
            }
            if (got != nb)
                throw std::runtime_error(name() + " is incomplete: make this grid again");
            src = buf.data();
        }
        return src;
    }
    std::string name() const { return std::filesystem::path(path).filename().generic_string(); }
    void check() const {
        if (kept && kept->lost())                   // (a mapped grid whose disk stopped answering: zeros were read)
            throw std::runtime_error("the disk with " + name() + " stopped answering: is it unplugged?");
    }
};

// a (m1', m2') plane's block sums: reduceat along the columns (axis 2) then the rows (axis 1)
void block_sums2(const double* v, int64_t m1, int64_t m2, const std::vector<int64_t>& e1, const std::vector<int64_t>& e2,
                 std::vector<double>& tmp, double* out) {
    const int64_t b1 = int64_t(e1.size()) - 1, b2 = int64_t(e2.size()) - 1;
    tmp.resize(static_cast<size_t>(m1 * b2));
    for (int64_t r = 0; r < m1; r++)
        for (int64_t j = 0; j < b2; j++) tmp[size_t(r * b2 + j)] = seg_sum(v + r * m2 + e2[size_t(j)], e2[size_t(j + 1)] - e2[size_t(j)]);
    for (int64_t i = 0; i < b1; i++)
        for (int64_t j = 0; j < b2; j++)
            out[i * b2 + j] = seg_sum(&tmp[size_t(e1[size_t(i)] * b2 + j)], e1[size_t(i + 1)] - e1[size_t(i)], b2);
    (void)m2;
}

// Block sums taken line by line, as block_sums2 takes them off a whole plane (the same additions in the same order)
// without holding the plane: a line's cells go into its blocks along axis 2 at once, those into the blocks along axis 1.
class LineBlocks {
public:
    // every block's sums are plain left-to-right ones (no more than 8 cells a side: pairwise_sum splits longer runs)
    static bool fits(const std::vector<int64_t>& e1, const std::vector<int64_t>& e2) {
        auto small = [](const std::vector<int64_t>& e) {
            for (size_t i = 0; i + 1 < e.size(); i++)
                if (e[i + 1] - e[i] > 8) return false;
            return true;
        };
        return small(e1) && small(e2);
    }
    LineBlocks(const std::vector<int64_t>& e1, const std::vector<int64_t>& e2) : e1_(e1), e2_(e2) {
        b2_ = int64_t(e2.size()) - 1;
        side_ = b2_ > 0 ? e2[1] - e2[0] : 0;
        for (int64_t j = 0; j < b2_; j++)
            if (e2[size_t(j + 1)] - e2[size_t(j)] != side_) side_ = 0;
        first_.resize(size_t(b2_)), rest_.resize(size_t(b2_));
    }
    // line(i): the cells of line i along axis 2, valid until the next call; out: (b1, b2)
    template <class Line>
    void sum(Line&& line, double* out) {
        const int64_t b1 = int64_t(e1_.size()) - 1;
        for (int64_t i = 0; i < b1; i++) {
            const int64_t from = e1_[size_t(i)], to = e1_[size_t(i + 1)];
            columns(line(from), first_.data());
            double* o = out + i * b2_;
            if (to - from <= 1) {
                std::copy(first_.begin(), first_.end(), o);
                continue;
            }
            std::fill(rest_.begin(), rest_.end(), 0.0);
            for (int64_t r = from + 1; r < to; r++) columns(line(r), o), add(rest_.data(), o);
            for (int64_t j = 0; j < b2_; j++) o[j] = first_[size_t(j)] + rest_[size_t(j)];
        }
    }

private:
    void add(double* to, const double* x) const {
        for (int64_t j = 0; j < b2_; j++) to[j] += x[j];
    }
    template <int K>
    void even(const double* v, double* out) const {
        for (int64_t j = 0; j < b2_; j++) {
            double r = 0.0;
            for (int k = 1; k < K; k++) r += v[j * K + k];
            out[j] = v[j * K] + r;
        }
    }
    void columns(const double* v, double* out) const {
        if (e2_[0] == 0 && side_ == 1) {
            std::copy(v, v + b2_, out);
            return;
        }
        if (e2_[0] == 0 && side_ == 2) return even<2>(v, out);
        if (e2_[0] == 0 && side_ == 4) return even<4>(v, out);
        if (e2_[0] == 0 && side_ == 8) return even<8>(v, out);
        for (int64_t j = 0; j < b2_; j++) out[j] = seg_sum(v + e2_[size_t(j)], e2_[size_t(j + 1)] - e2_[size_t(j)]);
    }
    const std::vector<int64_t>&e1_, &e2_;
    int64_t b2_ = 0, side_ = 0;                  // the cells of every block along axis 2 (0: not all the same)
    std::vector<double> first_, rest_;
};

// one map value a cell of a float32 grid: a scalar, a vector's or tensor's component, the length of all of them, or the
// shear tensor's magnitude
// (component_values' arithmetic; nullopt: a field it makes another way)
struct ShownValue {
    int ncomp = 1, at = 0;
    bool norm = false, magnitude = false;
    double factor = 1.0;
    void line(const float* p, int64_t cells, double* out) const {
        if (norm) {
            for (int64_t c = 0; c < cells; c++, p += ncomp) {
                double acc = 0.0;
                for (int q = 0; q < ncomp; q++) acc += double(p[q]) * double(p[q]);
                out[c] = std::sqrt(acc) * factor;
            }
        } else if (magnitude) {
            for (int64_t c = 0; c < cells; c++, p += ncomp) out[c] = shear_magnitude(p, ncomp) * factor;
        } else {
            for (int64_t c = 0; c < cells; c++) out[c] = double(p[c * ncomp + at]) * factor;
        }
    }
};
std::optional<ShownValue> shown_value(const OutputSet& o, const std::string& name, int ncomp, const std::string& component) {
    if (o.bytes != 4 || o.dim != 3 || is_curl_field(name) || is_class_part(component)) return std::nullopt;
    ShownValue s;
    s.ncomp = ncomp, s.factor = o.velocity_factor(name);
    if (ncomp > 1) {
        const ComponentRule rule = component_rule(name, ncomp, 3, component);
        if (rule.kind == ComponentRule::Kind::trace) return std::nullopt;
        s.norm = rule.kind == ComponentRule::Kind::norm;
        s.magnitude = rule.kind == ComponentRule::Kind::magnitude;
        s.at = rule.at;
    }
    return s;
}

// the cache of averaged windows and of prepared cubes (least recently used first)
// (never destroyed: a background preparation may still use them at exit)
std::mutex& g_cache = *new std::mutex;
std::list<std::pair<std::string, Average>>& g_volumes = *new std::list<std::pair<std::string, Average>>;
std::list<std::pair<std::string, std::shared_ptr<const Prepared>>>& g_prepared =
    *new std::list<std::pair<std::string, std::shared_ptr<const Prepared>>>;
std::atomic<bool> g_capped{false};

int64_t volumes_bytes_locked() {
    int64_t n = 0;
    for (const auto& e : g_volumes) n += e.second.size() * 4;
    return n;
}

}  // namespace

int workers() {
    const unsigned c = unsigned(machine_limits::usable_cpus(int(std::thread::hardware_concurrency())));
    const int all = std::max(2, std::min(8, int(c ? c : 4) - 2));
#ifdef _OPENMP
    if (background_thread()) return std::min(all, std::max(1, omp_get_max_threads()));       // (work ahead: as few as its OpenMP threads)
#endif
    return all;
}

void parallel_for(int64_t n, const std::function<void(int64_t)>& fn, Progress* progress, bool count) {
    if (n <= 0) return;
    std::atomic<int64_t> next{0};
    std::exception_ptr err;
    std::mutex err_lock;
    const std::atomic<bool>* const stop = cancel_flag();
    auto work = [&] {
        for (;;) {
            if ((progress && progress->cancel.load()) || is_cancelled(stop)) {
                std::lock_guard<std::mutex> l(err_lock);
                if (!err) err = std::make_exception_ptr(Cancelled());
                return;
            }
            {
                std::lock_guard<std::mutex> l(err_lock);
                if (err) return;
            }
            const int64_t i = next.fetch_add(1);
            if (i >= n) return;
            try {
                fn(i);
            } catch (...) {
                std::lock_guard<std::mutex> l(err_lock);
                if (!err) err = std::current_exception();
                return;
            }
            if (count && progress) progress->done.fetch_add(1);
        }
    };
    const int w = int(std::min<int64_t>(workers(), n));
    const bool quiet = background_thread();
    std::vector<std::thread> ts;
    for (int t = 1; t < w; t++)
        ts.emplace_back([&] {
            if (quiet) (void)lower_thread_qos();
            work();
        });
    work();
    for (auto& t : ts) t.join();
    if (err) std::rethrow_exception(err);
}

// ------------------------------------------------------------------------------------------ averaging the grid down
std::vector<int64_t> block_edges(int64_t count, int64_t m) {
    m = std::max<int64_t>(1, std::min(m, count));
    std::vector<int64_t> e(static_cast<size_t>(m + 1));
    const double step = double(count) / double(m);
    for (int64_t i = 0; i <= m; i++) e[size_t(i)] = int64_t(std::nearbyint(double(i) * step));
    e[size_t(m)] = count;
    return e;
}

std::vector<std::string> mass_sources(const OutputSet& o, const std::string& name) {
    std::vector<std::string> out;
    if (!is_mass_field(name) || o.dim != 3) return out;
    if (is_gas_average(name)) return o.has("gas_density") ? std::vector<std::string>{"gas_density"} : out;
    for (const char* f : {"density", "velocity"}) {
        const FieldFile* ff = o.file(f);
        if (!ff || pass_of(o, f) != pass_of(o, name) || (std::string(f) == "velocity" && ff->ncomp != 3)) break;
        out.push_back(f);
    }
    return out;
}

std::vector<std::string> sources(const OutputSet& o, const std::string& name) {
    if (name == "caustic" && fold_exact(o)) {
        std::vector<std::string> out;
        for (const char* n : {"caustic_class", "streams", "hidden_streams"})
            if (o.has(n)) out.push_back(n);
        return out;
    }
    std::vector<std::string> out{name};
    for (const auto& s : mass_sources(o, name)) out.push_back(s);
    return out;
}

namespace {
view3d::CellWindow window_of(const OutputSet& o, const V3& lo, const V3& hi) {
    const auto l = o.lo(), len = o.length();
    const double n = double(o.n);
    return view3d::cell_window(lo, hi, {l[0], l[1], l[2]}, {len[0] / n, len[1] / n, len[2] / n}, o.n);
}
}  // namespace

std::array<int64_t, 3> window_shape(const OutputSet& o, const V3& lo, const V3& hi, int detail) {
    const auto w = window_of(o, lo, hi);
    std::array<int64_t, 3> s{};
    for (int a = 0; a < 3; a++) s[size_t(a)] = int64_t(block_edges(int64_t(w.idx[size_t(a)].size()), detail).size()) - 1;
    return s;
}

double need_bytes(const std::array<int64_t, 3>& s) { return kBytesPerCell * double(s[0]) * double(s[1]) * double(s[2]); }

std::shared_ptr<const OutputSet> coarse_for_volume(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                                   const V3& lo, const V3& hi, int detail) {
    const FieldFile* ff = o->file(name);
    if (!ff || o->dim != 3 || ff->ncomp != 1 || is_curl_field(name) || name == "caustic" || o->parent) return nullptr;
    const std::string base = std::filesystem::path(ff->path).filename().generic_string();
    if (base.size() <= o->prefix.size() + 1 || coarse_mode(base.substr(o->prefix.size() + 1)) != "mean") return nullptr;
    const int64_t n = o->n;
    const auto w = window_of(*o, lo, hi);
    std::array<std::vector<int64_t>, 3> edges;
    for (int a = 0; a < 3; a++) edges[size_t(a)] = block_edges(int64_t(w.idx[size_t(a)].size()), detail);
    std::vector<int> levels = kCoarseLevels;
    std::sort(levels.begin(), levels.end());
    for (int level : levels) {
        const auto c = coarse_output(o, level);
        if (!c || !c->has(name)) continue;
        const int64_t f = n / level;
        const auto cw = window_of(*c, lo, hi);
        bool ok = true;
        for (int a = 0; a < 3 && ok; a++) {
            const auto& I = w.idx[size_t(a)];
            const auto& C = cw.idx[size_t(a)];
            if (int64_t(I.size()) != f * int64_t(C.size()) || I[0] != f * C[0]) ok = false;
            else {
                auto ce = block_edges(int64_t(C.size()), detail);
                for (auto& v : ce) v *= f;
                ok = ce == edges[size_t(a)];
            }
        }
        if (ok) return c;
    }
    return nullptr;
}

bool computed_field(const OutputSet& o, const std::string& name, const std::string& gradient) {
    return o.dim == 3 && o.from_velocity(name, gradient);
}

double computed_bytes(const OutputSet& o, const std::string& name) {
    const double cells = double(o.n) * double(o.n) * double(o.n);
    // the pipeline's grid read a plane at a time: the map's values only (float32)
    if (!o.mean_field_file(name).empty()) return cells * 4.0;
    // every component in float32, the map's values, and meanfield's transform arrays (about four of the grid's precision)
    return cells * (4.0 * o.ncomp(name) + 4.0 + 4.0 * o.bytes);
}

namespace {
// 'freed': the bytes the last computed grid gives back first
std::string memory_why_not(const OutputSet& o, const std::string& name, double freed = 0.0) {
    const double need = computed_bytes(o, name) + 2e9, free = available_memory_bytes() + freed;   // (2 GB left over)
    if (!(free > 0 && need > free)) return "";
    return "it needs " + gb::memory(need) + " and " + gb::memory(free) + " is free";
}

std::mutex& g_computed_lock = *new std::mutex;   // (never destroyed, as above)
std::pair<std::string, std::shared_ptr<const std::vector<char>>>& g_computed =
    *new std::pair<std::string, std::shared_ptr<const std::vector<char>>>;   // the last one, while a window changes

std::atomic<double> g_computing{0.0};             // what the one being computed takes (bytes)
struct Computing {
    explicit Computing(double bytes) { g_computing = bytes; }
    ~Computing() { g_computing = 0.0; }
};

// the map's values of a computed field over the whole grid (float32, C order): its components from the velocity
// (lamina meanfield's spectral derivatives), then the component the map shows, as a map's plane makes it
std::shared_ptr<const std::vector<char>> computed_cube(const OutputSet& o, const std::string& name,
                                                       const std::string& component, Progress* progress) {
    const FieldFile* v = o.file("velocity");
    const auto id = v ? file_identity(v->path) : std::nullopt;
    if (!id) throw std::runtime_error("this output has no velocity grid");
    const std::string key = *id + "|" + name + "|" + component;
    {
        std::lock_guard<std::mutex> l(g_computed_lock);
        if (g_computed.first == key) return g_computed.second;
        g_computed = {};                     // the one before freed first
    }
    if (const std::string why = memory_why_not(o, name); !why.empty()) throw std::runtime_error(why);
    const Computing taken(computed_bytes(o, name));
    const int64_t n = o.n, cells = n * n * n;
    const int nc = o.ncomp(name);
    if (const std::string written = o.mean_field_file(name); !written.empty()) {
        // the grid the pipeline wrote ('lamina meanfield'): read a plane at a time, nothing computed
        if (progress) progress->set_stage("reading"), progress->done = 0, progress->total = n;
        const int fd = ::open(written.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error(std::filesystem::path(written).filename().generic_string() + " cannot be read");
        auto out = std::make_shared<std::vector<char>>(static_cast<size_t>(cells) * 4);
        float* dst = reinterpret_cast<float*>(out->data());
        const int64_t per = n * n, plane = per * nc * o.bytes;
        try {
            parallel_for(n, [&](int64_t i) {
                std::vector<char> b(static_cast<size_t>(plane));
                int64_t got = 0;
                while (got < plane) {
                    const ssize_t r = ::pread(fd, b.data() + got, size_t(plane - got), off_t(i * plane + got));
                    if (r <= 0) throw std::runtime_error(std::filesystem::path(written).filename().generic_string() + " cannot be read");
                    got += r;
                }
                std::vector<double> arr(static_cast<size_t>(per * nc));
                for (int64_t j = 0; j < per * nc; j++) {
                    if (o.bytes == 4) {
                        float f;
                        std::memcpy(&f, b.data() + j * 4, 4);
                        arr[size_t(j)] = f;
                    } else {
                        std::memcpy(&arr[size_t(j)], b.data() + j * 8, 8);
                    }
                }
                const auto vals = component_values(o, name, arr, per, component);
                for (int64_t j = 0; j < per; j++) dst[i * per + j] = float(vals[size_t(j)]);
            }, progress);
        } catch (...) {
            ::close(fd);
            throw;
        }
        ::close(fd);
        std::lock_guard<std::mutex> l(g_computed_lock);
        // (kept while a job runs too: each window or detail change of the view read the whole file again otherwise;
        // the job's start and memory pressure let go of it, drop_computed)
        g_computed = {key, out};
        return out;
    }
    if (progress) progress->set_stage("computing"), progress->done = 0, progress->total = nc + 1;
    std::vector<std::unique_ptr<float[]>> comps(static_cast<size_t>(nc));
    mean_field_components(v->path, n, o.length()[0], o.bytes, name, [&](int c, const void* cube) {
        comps[size_t(c)].reset(new float[size_t(cells)]);            // (every value written below: no zero fill)
        float* const dst = comps[size_t(c)].get();
        parallel_for(n, [&](int64_t i) {
            const int64_t per = n * n, at = i * per;
            if (o.bytes == 4) std::copy_n(static_cast<const float*>(cube) + at, per, dst + at);
            else std::copy_n(static_cast<const double*>(cube) + at, per, dst + at);
        }, progress);
        if (progress) progress->done++;
    }, progress ? &progress->cancel : nullptr);
    if (progress && progress->cancel) throw Cancelled();
    auto out = std::make_shared<std::vector<char>>(static_cast<size_t>(cells) * 4);
    float* dst = reinterpret_cast<float*>(out->data());
    parallel_for(n, [&](int64_t i) {               // a plane at a time: component_values as a map's plane
        const int64_t per = n * n;
        std::vector<double> arr(static_cast<size_t>(per * nc));
        for (int64_t j = 0; j < per; j++)
            for (int c = 0; c < nc; c++) arr[size_t(j * nc + c)] = comps[size_t(c)][size_t(i * per + j)];
        const auto vals = component_values(o, name, arr, per, component);
        for (int64_t j = 0; j < per; j++) dst[i * per + j] = float(vals[size_t(j)]);
    }, progress);
    if (progress) progress->done = nc + 1;
    std::lock_guard<std::mutex> l(g_computed_lock);
    g_computed = {key, out};                        // (kept while a job runs too, as above)
    return out;
}
}  // namespace

bool computed_kept(const OutputSet& o, const std::string& name, const std::string& component) {
    const FieldFile* v = o.file("velocity");
    const auto id = v ? file_identity(v->path) : std::nullopt;
    if (!id) return false;
    std::lock_guard<std::mutex> l(g_computed_lock);
    return g_computed.second && g_computed.first == *id + "|" + name + "|" + component;
}

std::string computed_why_not(const OutputSet& o, const std::string& name, const std::string& component,
                             const std::string& gradient) {
    if (!computed_field(o, name, gradient) || computed_kept(o, name, component)) return "";
    return memory_why_not(o, name, computed_freed());
}

double computed_freed() {
    std::lock_guard<std::mutex> l(g_computed_lock);
    return (g_computed.second ? double(g_computed.second->size()) : 0.0) + g_computing;
}

int64_t drop_computed() {
    std::lock_guard<std::mutex> l(g_computed_lock);
    // (the bytes go back only where nothing else holds the cube: a 3D view averaging from it keeps it until it is done)
    const int64_t n = g_computed.second && g_computed.second.use_count() == 1 ? int64_t(g_computed.second->size()) : 0;
    free_later(g_computed);
    return n;
}

std::string volume_key(const OutputSet& o, const std::string& name, const std::string& component,
                       const view3d::CellWindow& w, int detail, const std::string& gradient) {
    std::ostringstream k;
    const bool computed = computed_field(o, name, gradient);
    if (computed) {                          // the velocity it is computed from
        const FieldFile* v = o.file("velocity");
        const auto id = v ? file_identity(v->path) : std::nullopt;
        if (!id) return "";
        k << "computed|" << *id << "|" << o.bytes << "|" << o.n << "|" << py_round(o.length()[0], 12) << ";";
    }
    for (const auto& s : sources(o, name)) {
        if (computed) break;
        const FieldFile* f = o.file(s);
        const auto id = f ? file_identity(f->path) : std::nullopt;
        if (!id) return "";
        k << *id << "|" << o.bytes << "|" << o.n << "|" << f->ncomp << ";";
    }
    k << name << ";" << component << ";";
    for (const auto& i : w.idx) k << (i.empty() ? -1 : i[0]) << "," << i.size() << ";";
    k << detail << ";" << py_round(o.velocity_factor(name), 12);
    return k.str();
}

void cap_volumes(bool on) { g_capped = on; }
bool volumes_capped() { return g_capped; }

int64_t drop_volumes() {
    int64_t n = 0;
    {
        std::lock_guard<std::mutex> l(g_cache);
        n = volumes_bytes_locked();
        for (const auto& e : g_prepared) n += e.second->bytes();
        free_later(g_volumes, g_prepared);
    }
    return n + drop_computed();   // ... and the computed field's whole grid (4 B a cell: 4.3 GB at 1024^3)
}

Average average_window(const std::shared_ptr<const OutputSet>& op, const std::string& name, const std::string& component,
                       const V3& lo, const V3& hi, int detail, Progress* progress, const std::string& gradient) {
    const bool computed = computed_field(*op, name, gradient);   // choice 48: computed from the velocity, in memory
    if (const auto c = computed ? nullptr : coarse_for_volume(op, name, lo, hi, detail)) {
        Average r = average_window(c, name, component, lo, hi, detail, progress);
        const auto w = window_of(*op, lo, hi);
        for (int a = 0; a < 3; a++) r.cells[size_t(a)] = int64_t(w.idx[size_t(a)].size());
        return r;
    }
    const OutputSet& o = *op;
    const int64_t n = o.n;
    const auto w = window_of(o, lo, hi);
    const std::string key = volume_key(o, name, component, w, detail, gradient);
    if (!key.empty()) {
        std::lock_guard<std::mutex> l(g_cache);
        for (auto it = g_volumes.begin(); it != g_volumes.end(); ++it)
            if (it->first == key) {
                g_volumes.splice(g_volumes.end(), g_volumes, it);
                return g_volumes.back().second;
            }
    }
    std::array<std::vector<int64_t>, 3> edges;
    std::array<int64_t, 3> shape{};
    std::array<bool, 3> full{};
    for (int a = 0; a < 3; a++) {
        const auto& I = w.idx[size_t(a)];
        edges[size_t(a)] = block_edges(int64_t(I.size()), detail);
        shape[size_t(a)] = int64_t(edges[size_t(a)].size()) - 1;
        full[size_t(a)] = int64_t(I.size()) == n && I[0] == 0;
    }
    const auto srcs = sources(o, name);
    std::shared_ptr<const std::vector<char>> mem;
    // (a part of the box, of a mean field the pipeline wrote: its own cells are read, nothing of the rest)
    const std::string written = computed && !(full[0] && full[1] && full[2]) && !computed_kept(o, name, component)
                                    ? o.mean_field_file(name) : "";
    if (computed && written.empty()) mem = computed_cube(o, name, component, progress);
    else
        for (const auto& s : srcs)
            if (!o.has(s)) throw std::runtime_error("this output has no " + s + " grid");
    Average base;
    base.lo = w.lo, base.hi = w.hi, base.key = key, base.shape = shape;
    for (int a = 0; a < 3; a++) base.cells[size_t(a)] = int64_t(w.idx[size_t(a)].size());
    const bool curl = !computed && is_curl_field(name);
    const FieldFile* own = computed ? nullptr : o.file(srcs[0]);
    const int nc_own = computed ? 1 : own->ncomp;
    const double factor = computed ? 1.0 : o.velocity_factor(name);   // a computed cube holds the map's values
    // the cached grid itself (the whole box at its own cells, a plain scalar as stored): no averaging
    if (!computed && full[0] && full[1] && full[2] && shape == std::array<int64_t, 3>{n, n, n} && srcs.size() == 1 && srcs[0] == name &&
        nc_own == 1 && !curl && factor == 1.0 && !is_class_part(component)) {
        if (auto cube = kept_cube(own->path); cube && int64_t(cube->size()) >= n * n * n * o.bytes) {
            if (o.bytes == 4) {
                base.owner = cube;
                base.values = reinterpret_cast<const float*>(cube->data());
                return base;
            }
            auto f = std::make_shared<std::vector<float>>(static_cast<size_t>(n * n * n));
            const double* d = reinterpret_cast<const double*>(cube->data());
            for (int64_t i = 0; i < n * n * n; i++) (*f)[size_t(i)] = float(d[i]);
            base.owner = f;
            base.values = f->data();
            return base;
        }
    }
    auto out = std::make_shared<std::vector<float>>(static_cast<size_t>(shape[0] * shape[1] * shape[2]));
    if (progress) progress->done = 0, progress->total = shape[0];
    const bool plain = computed || (srcs.size() == 1 && srcs[0] == name && nc_own == 1 && !curl && factor == 1.0 &&
                                    !is_class_part(component));
    const bool unit = shape[0] == int64_t(w.idx[0].size()) && shape[1] == int64_t(w.idx[1].size()) &&
                      shape[2] == int64_t(w.idx[2].size());
    const bool mass = !computed && srcs.size() > 1 && is_mass_field(name);
    const bool fold = !computed && name == "caustic" && fold_exact(o);
    const int64_t m1 = int64_t(w.idx[1].size()), m2 = int64_t(w.idx[2].size());
    const int64_t b1 = shape[1], b2 = shape[2];
    // the component of the dispersion tensor the mass rule weighs (its own component's pair of velocity axes)
    int t_comp = 0, ci = -1, cj = -1;
    bool diagonal = true;
    if (mass && nc_own > 1) {
        const auto comps = components(name, nc_own, o.dim);
        const auto it = std::find(comps.begin(), comps.end(), component);
        t_comp = it == comps.end() ? 0 : int(it - comps.begin());
        ci = kTensorIJ[size_t(t_comp)][0], cj = kTensorIJ[size_t(t_comp)][1];
        diagonal = ci == cj;
    }
    std::vector<std::unique_ptr<RowReader>> readers;
    if (!written.empty()) readers.push_back(std::make_unique<RowReader>(written, o.bytes, n * n * o.ncomp(name)));
    else if (computed) readers.push_back(std::make_unique<RowReader>(mem, 4, n * n));
    else
        for (const auto& s : srcs) readers.push_back(std::make_unique<RowReader>(o.file(s)->path, o.bytes, n * n * o.file(s)->ncomp));
    if (progress && computed) progress->set_stage("averaging"), progress->done = 0;

    // (the window's cells along axis 2 in one run: a window across the box's edge is taken cell by cell)
    const std::optional<ShownValue> shown = computed || mass || fold || srcs.size() != 1 || srcs[0] != name || (plain && unit)
                                                ? std::nullopt
                                                : shown_value(o, name, nc_own, component);
    const bool by_line = shown && w.idx[2].back() - w.idx[2].front() == m2 - 1 && LineBlocks::fits(edges[1], edges[2]);

    auto one = [&](int64_t j) {
        const int64_t r0 = edges[0][size_t(j)], r1 = edges[0][size_t(j + 1)];
        const int64_t rows = r1 - r0;
        std::vector<double> raw, taken, vals, line_of, sums(static_cast<size_t>(b1 * b2)), acc(static_cast<size_t>(b1 * b2), 0.0), tmp;
        std::vector<char> buf;
        float* dst = out->data() + j * b1 * b2;
        auto row_of = [&](size_t src, int64_t r, std::vector<double>& into) {
            const int nc = !written.empty() ? o.ncomp(name) : computed ? 1 : o.file(srcs[src])->ncomp;
            if (full[1] && full[2]) {
                readers[src]->read(w.idx[0][size_t(r)], raw, buf);
                into.swap(raw);
            } else {
                readers[src]->window(w.idx[0][size_t(r)], n, nc, w.idx[1], w.idx[2], into, line_of, buf);
            }
        };
        if (mass) {
            // sum rho (sigma^2 + (v - V)(v - V)) / sum rho, V the block's density-weighted velocity
            const size_t si = 0, sd = 1, sv = srcs.size() > 2 ? 2 : size_t(-1);
            std::vector<double> rho, vel, own_c, m(static_cast<size_t>(b1 * b2), 0.0), p(static_cast<size_t>(b1 * b2 * 3), 0.0), owns(static_cast<size_t>(b1 * b2), 0.0);
            std::vector<double> tw(static_cast<size_t>(m1 * m2)), tsum(static_cast<size_t>(b1 * b2));
            auto own_of = [&](const std::vector<double>& d) {
                own_c.resize(static_cast<size_t>(m1 * m2));
                for (int64_t i = 0; i < m1 * m2; i++) own_c[size_t(i)] = d[size_t(i * nc_own + t_comp)];
            };
            if (unit) {
                row_of(si, r0, taken);
                own_of(taken);
                for (int64_t i = 0; i < b1 * b2; i++) {
                    const double v = own_c[size_t(i)];
                    dst[i] = float(factor != 1.0 ? v * factor : v);
                }
                return;
            }
            // pass 1: the block's mass and momentum (and the plain sums of its own values, for a block without mass)
            for (int64_t r = r0; r < r1; r++) {
                row_of(sd, r, rho);
                block_sums2(rho.data(), m1, m2, edges[1], edges[2], tmp, tsum.data());
                for (size_t i = 0; i < tsum.size(); i++) m[i] = r == r0 ? tsum[i] : m[i] + tsum[i];
                if (sv != size_t(-1)) {
                    row_of(sv, r, vel);
                    for (int c = 0; c < 3; c++) {
                        for (int64_t i = 0; i < m1 * m2; i++) tw[size_t(i)] = rho[size_t(i)] * vel[size_t(i * 3 + c)];
                        block_sums2(tw.data(), m1, m2, edges[1], edges[2], tmp, tsum.data());
                        for (int64_t i = 0; i < b1 * b2; i++)
                            p[size_t(i * 3 + c)] = r == r0 ? tsum[size_t(i)] : p[size_t(i * 3 + c)] + tsum[size_t(i)];
                    }
                }
                row_of(si, r, taken);
                own_of(taken);
                block_sums2(own_c.data(), m1, m2, edges[1], edges[2], tmp, tsum.data());
                for (size_t i = 0; i < tsum.size(); i++) owns[i] = r == r0 ? tsum[i] : owns[i] + tsum[i];
            }
            std::vector<double> V(static_cast<size_t>(b1 * b2 * 3), 0.0);
            if (sv != size_t(-1))
                for (int64_t i = 0; i < b1 * b2; i++)
                    for (int c = 0; c < 3; c++) V[size_t(i * 3 + c)] = m[size_t(i)] > 0 ? p[size_t(i * 3 + c)] / m[size_t(i)] : 0.0;
            // which block each cell of the window's columns and rows lies in
            std::vector<int64_t> blk1(static_cast<size_t>(m1)), blk2(static_cast<size_t>(m2));
            for (int64_t a = 0; a < b1; a++)
                for (int64_t i = edges[1][size_t(a)]; i < edges[1][size_t(a + 1)]; i++) blk1[size_t(i)] = a;
            for (int64_t b = 0; b < b2; b++)
                for (int64_t i = edges[2][size_t(b)]; i < edges[2][size_t(b + 1)]; i++) blk2[size_t(i)] = b;
            std::vector<double> total(static_cast<size_t>(b1 * b2), 0.0);
            for (int64_t r = r0; r < r1; r++) {
                row_of(sd, r, rho);
                row_of(si, r, taken);
                own_of(taken);
                if (sv != size_t(-1)) row_of(sv, r, vel);
                for (int64_t a = 0; a < m1; a++)
                    for (int64_t b = 0; b < m2; b++) {
                        const size_t i = size_t(a * m2 + b);
                        double wv = rho[i] * own_c[i];
                        if (sv != size_t(-1)) {
                            const size_t B = size_t(blk1[size_t(a)] * b2 + blk2[size_t(b)]);
                            double dv[3];
                            for (int c = 0; c < 3; c++) dv[c] = vel[i * 3 + size_t(c)] - V[B * 3 + size_t(c)];
                            const double spread = ci < 0 ? dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] : dv[ci] * dv[cj];
                            wv = wv + rho[i] * spread;
                        }
                        tw[i] = wv;
                    }
                block_sums2(tw.data(), m1, m2, edges[1], edges[2], tmp, tsum.data());
                for (size_t i = 0; i < tsum.size(); i++) total[i] = r == r0 ? tsum[i] : total[i] + tsum[i];
            }
            for (int64_t a = 0; a < b1; a++)
                for (int64_t b = 0; b < b2; b++) {
                    const size_t i = size_t(a * b2 + b);
                    const double count = double(rows) * double(edges[1][size_t(a + 1)] - edges[1][size_t(a)]) *
                                         double(edges[2][size_t(b + 1)] - edges[2][size_t(b)]);
                    double v = m[i] > 0 ? total[i] / m[i] : owns[i] / count;
                    if (diagonal && m[i] > 0) v = std::max(v, 0.0);
                    dst[i] = float(factor != 1.0 ? v * factor : v);
                }
            return;
        }
        if (by_line) {                         // the shown value's blocks summed as its lines are read
            LineBlocks blocks(edges[1], edges[2]);
            std::vector<double> line(static_cast<size_t>(m2));
            const int64_t per_line = n * shown->ncomp;
            for (int64_t r = r0; r < r1; r++) {
                // (a grid not held: some lines at a time, so that the copies stay in the processor's own memory)
                const float* p = nullptr;
                int64_t held = 0, end = 0;     // the grid's lines [held, end) at p
                blocks.sum([&](int64_t i) {
                    const int64_t at = w.idx[1][size_t(i)];
                    if (!p || at < held || at >= end) {
                        held = at, end = std::min(n, at + kLinesAtOnce);
                        p = reinterpret_cast<const float*>(
                            readers[0]->stored(w.idx[0][size_t(r)], held * per_line, (end - held) * per_line, buf));
                    }
                    shown->line(p + (at - held) * per_line + w.idx[2][0] * shown->ncomp, m2, line.data());
                    return line.data();
                }, sums.data());
                readers[0]->check();
                for (size_t i = 0; i < sums.size(); i++) acc[i] = r == r0 ? sums[i] : acc[i] + sums[i];
            }
        }
        std::vector<double> rs, rh;            // the fold flag's other grids
        for (int64_t r = r0; r < r1 && !by_line; r++) {
            if (fold) {
                std::vector<double> cl, st, hd;
                for (size_t s = 0; s < srcs.size(); s++) {
                    row_of(s, r, taken);
                    (srcs[s] == "caustic_class" ? cl : srcs[s] == "streams" ? st : hd) = taken;
                }
                vals.assign(static_cast<size_t>(m1 * m2), 0.0);
                const float tol = 1e-3f;
                for (size_t i = 0; i < vals.size(); i++) {
                    bool f = !st.empty() && (float(st[i]) - 1.0f) > tol;
                    if (!hd.empty()) f = f || (int32_t(std::nearbyint(float(hd[i]))) & 1) != 0;
                    if (!cl.empty()) f = f || ((int64_t(cl[i]) & 3) == 3);
                    vals[i] = f ? 1.0 : 0.0;
                }
            } else {
                row_of(0, r, taken);
                if (!written.empty()) {          // (as computed_cube holds them: the map's values in float32)
                    vals = component_values(o, name, taken, m1 * m2, component);
                    for (double& v : vals) v = float(v);
                } else if (plain) vals.swap(taken);
                else vals = component_values(o, name, taken, m1 * m2, component);
            }
            if (plain && unit) {
                for (int64_t i = 0; i < b1 * b2; i++) dst[i] = float(vals[size_t(i)]) + 0.0f;
                return;
            }
            block_sums2(vals.data(), m1, m2, edges[1], edges[2], tmp, sums.data());
            for (size_t i = 0; i < sums.size(); i++) acc[i] = r == r0 ? sums[i] : acc[i] + sums[i];
        }
        for (int64_t a = 0; a < b1; a++)
            for (int64_t b = 0; b < b2; b++) {
                const double count = (double(rows) * double(edges[1][size_t(a + 1)] - edges[1][size_t(a)])) *
                                     double(edges[2][size_t(b + 1)] - edges[2][size_t(b)]);
                dst[a * b2 + b] = float(acc[size_t(a * b2 + b)] / count);
            }
    };
    parallel_for(shape[0], one, progress, true);
    Average res = base;
    res.owner = out;
    res.values = out->data();
    if (!key.empty()) {
        const int64_t budget = g_capped ? 0 : kVolumeCacheBytes;
        std::lock_guard<std::mutex> l(g_cache);
        // (one made ahead goes first when the room is short)
        if (res.size() * 4 <= budget) g_volumes.emplace(background_thread() ? g_volumes.begin() : g_volumes.end(), key, res);
        while (!g_volumes.empty() && volumes_bytes_locked() > budget) g_volumes.pop_front();
    }
    return res;
}

double read_bytes(const std::shared_ptr<const OutputSet>& op, const std::string& name, const std::string& component,
                  const V3& lo, const V3& hi, int detail, const std::string& gradient) {
    const bool computed = computed_field(*op, name, gradient);
    const auto coarse = computed ? nullptr : coarse_for_volume(op, name, lo, hi, detail);
    const OutputSet& o = coarse ? *coarse : *op;
    const auto w = window_of(o, lo, hi);
    const std::string key = volume_key(o, name, component, w, detail, gradient);
    if (key.empty()) return kInf;
    {
        std::lock_guard<std::mutex> l(g_cache);
        for (const auto& e : g_volumes)
            if (e.first == key) return 0;
    }
    const double rows = double(w.idx[0].size()), lines = double(w.idx[1].size()), n = double(o.n);
    if (computed) {
        if (computed_kept(o, name, component)) return 0;
        const std::string file = o.mean_field_file(name);
        return file.empty() ? kInf : (rows < n || lines < n ? rows * lines * n : n * n * n) * o.ncomp(name) * o.bytes;
    }
    double sum = 0;
    for (const auto& src : sources(o, name))
        if (const FieldFile* f = o.file(src); f && !kept_cube(f->path)) sum += rows * lines * n * f->ncomp * o.bytes;
    return sum;
}

std::shared_ptr<const OutputSet> first_look(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                            const std::string& gradient, std::vector<int> levels) {
    std::sort(levels.begin(), levels.end());
    for (const int level : levels)
        if (auto c = preview_output(o, name, gradient, {level})) return c;
    return nullptr;
}

std::optional<std::vector<float>> shrink(const float* v, const std::array<int64_t, 3>& shape, int most,
                                         std::array<int64_t, 3>& os, Progress* progress) {
    if (std::min({shape[0], shape[1], shape[2]}) < 32) return std::nullopt;
    std::array<std::vector<int64_t>, 3> e;
    for (int a = 0; a < 3; a++) {
        e[size_t(a)] = block_edges(shape[size_t(a)], std::min<int64_t>(most, (shape[size_t(a)] + 1) / 2));
        os[size_t(a)] = int64_t(e[size_t(a)].size()) - 1;
    }
    std::vector<float> out(static_cast<size_t>(os[0] * os[1] * os[2]));
    const int64_t n1 = shape[1], n2 = shape[2];
    parallel_for(os[0], [&](int64_t j) {
        std::vector<double> row(static_cast<size_t>(n1 * n2)), tmp, sums(static_cast<size_t>(os[1] * os[2])), acc(static_cast<size_t>(os[1] * os[2]));
        const int64_t r0 = e[0][size_t(j)], r1 = e[0][size_t(j + 1)];
        const bool by_line = LineBlocks::fits(e[1], e[2]);
        LineBlocks blocks(e[1], e[2]);
        for (int64_t r = r0; r < r1; r++) {
            const float* src = v + r * n1 * n2;
            if (by_line) {
                blocks.sum([&](int64_t i) {
                    for (int64_t k = 0; k < n2; k++) row[size_t(k)] = src[i * n2 + k];
                    return row.data();
                }, sums.data());
            } else {
                for (int64_t i = 0; i < n1 * n2; i++) row[size_t(i)] = src[i];
                block_sums2(row.data(), n1, n2, e[1], e[2], tmp, sums.data());
            }
            for (size_t i = 0; i < sums.size(); i++) acc[i] = r == r0 ? sums[i] : acc[i] + sums[i];
        }
        for (int64_t a = 0; a < os[1]; a++)
            for (int64_t b = 0; b < os[2]; b++)
                out[size_t((j * os[1] + a) * os[2] + b)] =
                    float(acc[size_t(a * os[2] + b)] / ((double(r1 - r0) * double(e[1][size_t(a + 1)] - e[1][size_t(a)])) *
                                                       double(e[2][size_t(b + 1)] - e[2][size_t(b)])));
    }, progress);
    return out;
}

// ------------------------------------------------------------------------------------------------------ levels
void scaled_into(const float* v, int64_t n, bool log, float floor, float* out) {
    if (!log) {
        std::memcpy(out, v, size_t(n) * 4);
        return;
    }
    for (int64_t i = 0; i < n; i++) {
        const float x = v[i];
        out[i] = std::isnan(x) ? x : std::log10(std::max(x, floor));
    }
}

std::pair<std::pair<double, double>, double> value_range(const float* v, const std::array<int64_t, 3>& shape, bool log,
                                                         Progress* progress) {
    const int64_t per = shape[1] * shape[2];
    const int64_t chunks = (shape[0] + 7) / 8;
    std::vector<std::array<double, 3>> parts(static_cast<size_t>(chunks));
    parallel_for(chunks, [&](int64_t k) {
        const int64_t i0 = k * 8 * per, i1 = std::min(shape[0], (k + 1) * 8) * per;
        // (as whole numbers in the floats' order, many at a time: a float's bits, a negative one's turned over)
        constexpr int32_t kMost = std::numeric_limits<int32_t>::max(), kInfBits = 0x7f800000;
        int32_t lo = kMost, hi = -kMost, pos = kMost;
        const auto* b = v + i0;
        for (int64_t i = 0; i < i1 - i0; i++) {
            const int32_t x = std::bit_cast<int32_t>(b[i]), size = x & 0x7fffffff;
            const int32_t at = x < 0 ? -size : size;
            const bool finite = size < kInfBits;
            lo = std::min(lo, finite ? at : kMost), hi = std::max(hi, finite ? at : -kMost);
            pos = std::min(pos, finite && at > 0 ? at : kMost);
        }
        auto value = [](int32_t at) { return double(std::bit_cast<float>(at < 0 ? int32_t(uint32_t(-at) | 0x80000000u) : at)); };
        parts[size_t(k)] = {lo == kMost ? kInf : value(lo), hi == -kMost ? -kInf : value(hi), pos == kMost ? kInf : value(pos)};
    }, progress);
    double vmin = kInf, vmax = -kInf, pmin = kInf;
    for (const auto& p : parts) vmin = std::min(vmin, p[0]), vmax = std::max(vmax, p[1]), pmin = std::min(pmin, p[2]);
    const double floor = std::isfinite(pmin) ? pmin : 1.0;
    double lo, hi;
    if (log) {
        lo = std::log10(floor);
        hi = std::isfinite(vmax) ? std::log10(std::max(vmax, floor)) : std::log10(floor);
    } else if (std::isfinite(vmin)) {
        lo = vmin, hi = vmax;
    } else {
        lo = 0.0, hi = 1.0;
    }
    return {{lo, hi}, floor};
}

namespace {
template <class T>
void quantize_t(T* s, int64_t n, std::pair<double, double> qrange, uint8_t* out) {
    double qlo = qrange.first, qhi = qrange.second;
    if (!(qhi > qlo)) qhi = qlo + 1.0;
    const T a = T(qlo), b = T(qhi - qlo), L = T(kLevels - 2);
    for (int64_t i = 0; i < n; i++) {
        T x = s[i];
        if (!std::isfinite(x)) {
            out[i] = 0;
            continue;
        }
        x = x - a;
        x = x / b;
        x = x * L;
        x = std::nearbyint(x);
        x = std::max(x, T(0));
        x = std::min(x, L);
        x = x + T(1);
        out[i] = uint8_t(x);
    }
}
}  // namespace

void quantize_into(float* s, int64_t n, std::pair<double, double> qrange, uint8_t* out) {
    const double big = std::numeric_limits<float>::max();
    if (std::max(std::abs(qrange.first), std::abs(qrange.second - qrange.first)) <= big) {
        quantize_t<float>(s, n, qrange, out);
        return;
    }
    std::vector<double> d(s, s + n);
    quantize_t<double>(d.data(), n, qrange, out);
}

namespace {
// Logarithm and quantising in one look-up: a level begins at one value (the scale only rises), found once per level by
// halving with the same arithmetic a cell would get, so a cell needs no logarithm. ok(): the scale was checked to rise
// around every such value. T: float (a cube's cells) or double (its block means); below: every value under `floor`.
template <class T>
class LogLevels {
    using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;

public:
    template <class Level>
    LogLevels(T floor, Level&& level) : ok_(floor > 0) {
        if (!ok_) return;
        const Bits lowest = std::bit_cast<Bits>(floor), most = std::bit_cast<Bits>(std::numeric_limits<T>::max());
        auto at = [&](Bits b) { return int(level(std::bit_cast<T>(b))); };
        base_ = at(lowest);
        begins_.fill(kPast);
        for (int l = 0; l <= base_; l++) begins_[size_t(l)] = 0;
        Bits from = lowest;
        for (int l = base_ + 1; l <= at(most); l++) {
            Bits lo = from, hi = most;           // at(lo) < l <= at(hi)
            if (at(lo) >= l) hi = lo;
            while (hi - lo > 1) {
                const Bits mid = lo + (hi - lo) / 2;
                (at(mid) >= l ? hi : lo) = mid;
            }
            begins_[size_t(l)] = hi;
            for (Bits x = hi > lowest + 8 ? hi - 8 : lowest; x < hi + 8 && x <= most; x++) ok_ = ok_ && (at(x) >= l) == (x >= hi);
            from = lo;
        }
        table_.resize(size_t(kPast >> kShift));
        int l = base_;
        for (size_t k = 0; k < table_.size(); k++) {
            while (l < kLevels - 1 && begins_[size_t(l + 1)] <= Bits(k) << kShift) l++;
            table_[k] = uint8_t(l);
        }
    }
    bool ok() const { return ok_; }
    uint8_t level(T x) const {
        const Bits b = std::bit_cast<Bits>(x);
        if (b >= kPast) return x <= 0 ? uint8_t(base_) : uint8_t(0);      // under the floor; an infinity or no value: 0
        int l = table_[size_t(b >> kShift)];
        while (b >= begins_[size_t(l + 1)]) l++;
        return uint8_t(l);
    }

private:
    static constexpr Bits kPast = std::bit_cast<Bits>(std::numeric_limits<T>::infinity());
    static constexpr int kShift = sizeof(T) == 4 ? 14 : 45;
    bool ok_;
    int base_ = 1;
    std::array<Bits, kLevels + 1> begins_{};     // the first value (its bits) of each level
    std::vector<uint8_t> table_;                 // the level at the start of each run of 2^kShift values
};

// Levels of any spacing in one look-up: each begins half way from the one before it
class SpacedLevels {
public:
    explicit SpacedLevels(const std::vector<double>& levels) {
        for (size_t l = 2; l < size_t(kLevels); l++) begins_[l] = float(0.5 * (levels[l - 1] + levels[l]));
        int l = 1;
        for (uint32_t k = 0; k < table_.size(); k++) {
            const uint32_t at = k << 16;                                  // (the floats in their order, 2^16 to a piece)
            const float x = std::bit_cast<float>(at >> 31 ? at & 0x7fffffffu : ~at);
            while (l < kLevels - 1 && x >= begins_[size_t(l + 1)]) l++;
            table_[k] = uint8_t(l);
        }
    }
    uint8_t level(float x) const {
        if (!std::isfinite(x)) return 0;
        const uint32_t b = std::bit_cast<uint32_t>(x);
        int l = table_[(b >> 31 ? ~b : b | 0x80000000u) >> 16];
        while (l < kLevels - 1 && x >= begins_[size_t(l + 1)]) l++;
        return uint8_t(l);
    }

private:
    std::array<float, kLevels> begins_{};
    std::array<uint8_t, 65536> table_{};
};

// the cells by the first 16 bits of their value (sign, power of two, seven bits more), two counts for each: those at the
// very start of that piece (every whole number up to 256 is one), and the rest of it
constexpr size_t kPieces = 65536, kSign = 32768, kPiecesFinite = 0x7f80;

std::vector<int64_t> spread_of(const Average& avg, Progress* progress) {
    std::vector<int64_t> all(2 * kPieces, 0);
    std::mutex add;
    const int64_t size = avg.size(), per = std::max(kChunkCells, (size + 63) / 64), chunks = (size + per - 1) / per;
    parallel_for(chunks, [&](int64_t k) {
        std::vector<uint32_t> c(2 * kPieces, 0);
        for (int64_t i = k * per; i < std::min(size, (k + 1) * per); i++) {
            const uint32_t b = std::bit_cast<uint32_t>(avg.values[i]);
            c[2 * (b >> 16) + ((b & 0xffffu) != 0)]++;
        }
        std::lock_guard<std::mutex> l(add);
        for (size_t j = 0; j < c.size(); j++) all[j] += c[j];
    }, progress);
    return all;
}

double cells_in(const std::vector<int64_t>& spread) {                     // (infinities and cells without a value aside)
    double n = 0;
    for (size_t sign : {size_t(0), kSign})
        for (size_t j = 2 * sign; j < 2 * (sign + kPiecesFinite); j++) n += double(spread[j]);
    return n;
}

// the value below which this share of the cells lies, to the piece
double value_at(const std::vector<int64_t>& spread, double share) {
    const double want = share * cells_in(spread);
    double n = 0;
    auto take = [&](size_t j) { return (n += double(spread[2 * j] + spread[2 * j + 1])) >= want; };
    for (size_t j = kSign + kPiecesFinite; j-- > kSign;)
        if (take(j)) return std::bit_cast<float>(uint32_t(j) << 16);
    for (size_t j = 0; j < kPiecesFinite; j++)
        if (take(j)) return std::bit_cast<float>(uint32_t(j) << 16);
    return 0.0;
}

// a linear scale's levels where evenly spaced ones would leave the middle 98 % of the cells fewer than kFewLevels: about
// even across those, further out each a constant factor further (none: they are well as they are)
constexpr double kFewLevels = 64;
std::optional<std::vector<double>> fitted_levels(const std::vector<int64_t>& spread, std::pair<double, double> q) {
    const double least = value_at(spread, 0.01), most = value_at(spread, 0.99), all = q.second - q.first;
    if ((most - least) / all * double(kLevels - 2) >= kFewLevels) return std::nullopt;
    const double middle = value_at(spread, 0.5), unit = std::max(0.25 * (most - least), 1e-4 * all);
    const double from = std::asinh((q.first - middle) / unit), to = std::asinh((q.second - middle) / unit);
    std::vector<double> v = level_values({from, to});
    for (int l = 1; l < kLevels; l++) v[size_t(l)] = middle + unit * std::sinh(v[size_t(l)]);
    v[1] = q.first, v.back() = q.second;
    return v;
}
}  // namespace

std::vector<double> level_values(std::pair<double, double> q) {
    std::vector<double> v(kLevels);
    for (int i = 0; i < kLevels; i++) v[size_t(i)] = q.first + (double(i) - 1.0) / double(kLevels - 2) * (q.second - q.first);
    v[0] = -kInf;
    return v;
}

double percentile_level(const std::vector<int64_t>& counts, const std::vector<double>& levels, double pct) {
    std::vector<double> c(static_cast<size_t>(kLevels - 1));
    double s = 0;
    for (int i = 1; i < kLevels; i++) c[size_t(i - 1)] = (s += double(counts[size_t(i)]));
    if (!(c.back() > 0)) return levels[1];
    const double x = pct / 100.0 * c.back();
    const int64_t k = int64_t(std::lower_bound(c.begin(), c.end(), x) - c.begin());
    return levels[size_t(1 + std::min<int64_t>(k, kLevels - 2))];
}

int64_t Prepared::bytes() const {
    return (q ? int64_t(q->size()) : 0) + (coarse ? int64_t(coarse->size()) : 0);
}

namespace {
std::string prep_key(const std::string& k, bool log, bool fitted) { return k.empty() ? "" : k + (log ? "|log" : fitted ? "|fitted" : "|lin"); }
}  // namespace

std::shared_ptr<const Prepared> prepared_hit(const std::shared_ptr<const OutputSet>& op, const std::string& name,
                                             const std::string& component, const V3& lo, const V3& hi, int detail, bool log,
                                             const std::string& gradient, bool fitted) {
    const auto coarse = computed_field(*op, name, gradient) ? nullptr : coarse_for_volume(op, name, lo, hi, detail);
    const OutputSet& o = coarse ? *coarse : *op;             // (whose grid average_window reads)
    const std::string key = prep_key(volume_key(o, name, component, window_of(o, lo, hi), detail, gradient), log, fitted);
    if (key.empty()) return nullptr;
    std::lock_guard<std::mutex> l(g_cache);
    for (auto it = g_prepared.begin(); it != g_prepared.end(); ++it)
        if (it->first == key) {
            g_prepared.splice(g_prepared.end(), g_prepared, it);
            return g_prepared.back().second;
        }
    return nullptr;
}

std::shared_ptr<const Prepared> prepare(const Average& avg, bool log, Progress* progress, bool fitted) {
    const std::string key = prep_key(avg.key, log, fitted);
    if (!key.empty()) {
        std::lock_guard<std::mutex> l(g_cache);
        for (auto it = g_prepared.begin(); it != g_prepared.end(); ++it)
            if (it->first == key) {
                g_prepared.splice(g_prepared.end(), g_prepared, it);
                return g_prepared.back().second;
            }
    }
    if (progress) progress->set_stage("colouring");
    auto p = std::make_shared<Prepared>();
    const auto range = value_range(avg.values, avg.shape, log, progress);
    auto qrange = range.first;
    const auto floor = range.second;
    p->spread = spread_of(avg, progress);
    std::optional<std::vector<double>> levels;
    if (fitted && !log && qrange.second > qrange.first) levels = fitted_levels(p->spread, qrange);
    const auto spaced = levels ? std::make_unique<SpacedLevels>(*levels) : nullptr;
    if (!(qrange.second > qrange.first)) qrange.second = qrange.first + 1.0;
    const int64_t per = avg.shape[1] * avg.shape[2];
    auto q = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(avg.size()));
    const int64_t rows = std::max<int64_t>(1, kChunkCells / std::max<int64_t>(1, per));
    const int64_t chunks = (avg.shape[0] + rows - 1) / rows;
    std::vector<std::vector<int64_t>> counts(static_cast<size_t>(chunks), std::vector<int64_t>(kLevels, 0));
    std::optional<LogLevels<float>> look;
    if (log)
        look.emplace(float(floor), [&](float x) {
            uint8_t l;
            float y;
            scaled_into(&x, 1, true, float(floor), &y);
            quantize_into(&y, 1, qrange, &l);
            return l;
        });
    if (look && !look->ok()) look.reset();
    parallel_for(chunks, [&](int64_t k) {
        const int64_t i0 = k * rows * per, i1 = std::min(avg.shape[0], (k + 1) * rows) * per;
        if (look) {
            for (int64_t i = i0; i < i1; i++) (*q)[size_t(i)] = look->level(avg.values[i]);
        } else if (spaced) {
            for (int64_t i = i0; i < i1; i++) (*q)[size_t(i)] = spaced->level(avg.values[i]);
        } else {
            std::vector<float> s(static_cast<size_t>(i1 - i0));
            scaled_into(avg.values + i0, i1 - i0, log, float(floor), s.data());
            quantize_into(s.data(), i1 - i0, qrange, q->data() + i0);
        }
        // (four counters side by side: neighbours mostly share a level, and one counter would wait for itself)
        std::array<std::array<uint32_t, kLevels>, 4> c{};
        const uint8_t* l = q->data() + i0;
        const int64_t n = i1 - i0;
        int64_t i = 0;
        for (; i + 4 <= n; i += 4) c[0][l[i]]++, c[1][l[i + 1]]++, c[2][l[i + 2]]++, c[3][l[i + 3]]++;
        for (; i < n; i++) c[0][l[i]]++;
        for (size_t b = 0; b < kLevels; b++) counts[size_t(k)][b] = int64_t(c[0][b]) + c[1][b] + c[2][b] + c[3][b];
    }, progress);
    p->counts.assign(kLevels, 0);
    for (const auto& c : counts)
        for (int i = 0; i < kLevels; i++) p->counts[size_t(i)] += c[size_t(i)];
    std::array<int64_t, 3> cs{};
    if (auto small = shrink(avg.values, avg.shape, kCoarseMax, cs, progress)) {
        std::vector<float> s(small->size());
        scaled_into(small->data(), int64_t(s.size()), log, float(floor), s.data());
        auto qc = std::make_shared<std::vector<uint8_t>>(s.size());
        if (spaced)
            for (size_t i = 0; i < s.size(); i++) (*qc)[i] = spaced->level(s[i]);
        else quantize_into(s.data(), int64_t(s.size()), qrange, qc->data());
        p->coarse = qc;
        p->coarse_shape = cs;
    }
    p->q = q;
    p->shape = avg.shape;
    p->qrange = qrange;
    p->fitted = bool(levels);
    p->levels = levels ? *levels : level_values(qrange);
    p->lo = avg.lo, p->hi = avg.hi, p->cells = avg.cells, p->log = log, p->key = key;
    if (!key.empty() && !g_capped && !(progress && progress->cancel)) {
        std::lock_guard<std::mutex> l(g_cache);
        g_prepared.emplace_back(key, p);
        auto total = [&] {
            int64_t t = 0;
            for (const auto& e : g_prepared) t += e.second->bytes();
            return t;
        };
        while (g_prepared.size() > 1 && total() > kPreparedBytes) g_prepared.pop_front();
    }
    return p;
}

// ------------------------------------------------------------------------------------------ the transfer function
double opacity_curve(double t, double gamma) { return std::pow(std::clamp(t, 0.0, 1.0), gamma); }

std::vector<double> level_slopes(const Prepared& p, const std::vector<uint8_t>* region) {
    if (!region && p.slopes) return *p.slopes;
    std::vector<double> out(kLevels, NAN);
    const auto& q = *p.q;
    const auto& m = p.shape;
    if (std::min({m[0], m[1], m[2]}) >= 3) {
        const int64_t s = std::max<int64_t>(1, int64_t(std::ceil(std::pow(double(q.size()) / double(kSlopeSamples), 1.0 / 3.0))));
        std::vector<int64_t> n(kLevels, 0);
        std::vector<double> wsum(kLevels, 0.0);
        auto at = [&](int64_t i, int64_t j, int64_t k) { return q[size_t((i * m[1] + j) * m[2] + k)]; };
        for (int64_t i = 1; i < m[0] - 1; i += s)
            for (int64_t j = 1; j < m[1] - 1; j += s)
                for (int64_t k = 1; k < m[2] - 1; k += s) {
                    if (region && !(*region)[size_t((i * m[1] + j) * m[2] + k)]) continue;
                    float g2 = 0.0f;
                    const float d0 = float(at(i + 1, j, k)) - float(at(i - 1, j, k));
                    const float d1 = float(at(i, j + 1, k)) - float(at(i, j - 1, k));
                    const float d2 = float(at(i, j, k + 1)) - float(at(i, j, k - 1));
                    g2 += (0.5f * d0) * (0.5f * d0);
                    g2 += (0.5f * d1) * (0.5f * d1);
                    g2 += (0.5f * d2) * (0.5f * d2);
                    const uint8_t c = at(i, j, k);
                    n[c]++;
                    wsum[c] += double(std::sqrt(g2));
                }
        for (int l = 0; l < kLevels; l++)
            out[size_t(l)] = n[size_t(l)] > 0 ? wsum[size_t(l)] / double(n[size_t(l)]) * (p.qrange.second - p.qrange.first) / double(kLevels - 2) : NAN;
        out[0] = NAN;
    }
    if (!region) p.slopes = std::make_shared<const std::vector<double>>(out);
    return out;
}

BlockLevels block_levels(const Prepared& p, bool above) {
    const auto& q = *p.q;
    const auto m = p.shape;
    BlockLevels r;
    r.above = above;
    const int64_t f = std::max<int64_t>(1, int64_t(std::ceil(double(std::max({m[0], m[1], m[2]})) / double(kBasinCells))));
    r.f = f;
    for (int a = 0; a < 3; a++) r.nb[size_t(a)] = (m[size_t(a)] + f - 1) / f;
    const auto nb = r.nb;
    r.v.assign(static_cast<size_t>(nb[0] * nb[1] * nb[2]), above ? 255 : 0);
    // block rows i / f in parallel: each owns its blocks
    parallel_for(nb[0], [&](int64_t bi0) {
        std::vector<uint8_t> line(static_cast<size_t>(m[2]));      // the blocks' extremes over axes 0 and 1, then along 2
        for (int64_t bj = 0; bj < nb[1]; bj++) {
            std::fill(line.begin(), line.end(), above ? uint8_t(255) : uint8_t(0));
            for (int64_t i = bi0 * f; i < std::min(m[0], (bi0 + 1) * f); i++)
                for (int64_t j = bj * f; j < std::min(m[1], (bj + 1) * f); j++) {
                    const uint8_t* row = q.data() + (i * m[1] + j) * m[2];
                    uint8_t* l = line.data();
                    if (above)
                        for (int64_t k = 0; k < m[2]; k++) l[k] = std::min(l[k], row[k]);
                    else
                        for (int64_t k = 0; k < m[2]; k++) l[k] = std::max(l[k], row[k] == 0 ? uint8_t(255) : row[k]);
                }
            uint8_t* h = r.v.data() + (bi0 * nb[1] + bj) * nb[2];
            for (int64_t k = 0; k < m[2]; k++) h[k / f] = above ? std::min(h[k / f], line[size_t(k)]) : std::max(h[k / f], line[size_t(k)]);
        }
    });
    return r;
}

std::optional<BasinBlocks> basin_blocks(const Prepared& p, const V3& centre, double top, bool above,
                                        const BlockLevels* blocks) {
    const auto m = p.shape;
    std::array<int64_t, 3> c{};
    for (int a = 0; a < 3; a++) {
        c[size_t(a)] = int64_t(std::floor((centre[size_t(a)] - p.lo[size_t(a)]) / (p.hi[size_t(a)] - p.lo[size_t(a)]) * double(m[size_t(a)])));
        if (c[size_t(a)] < 0 || c[size_t(a)] >= m[size_t(a)]) return std::nullopt;
    }
    int top_level = -1;
    if (above) {
        for (int l = kLevels - 1; l >= 1; l--)
            if (p.levels[size_t(l)] > top) top_level = l;
    } else {
        for (int l = 1; l < kLevels; l++)
            if (p.levels[size_t(l)] < top) top_level = l;
    }
    if (top_level < 0) return std::nullopt;
    BlockLevels own;
    if (!blocks || blocks->above != above) own = block_levels(p, above), blocks = &own;
    const auto& high = blocks->v;
    const int64_t f = blocks->f;
    const auto nb = blocks->nb;
    const int64_t NB = nb[0] * nb[1] * nb[2];
    auto bi = [&](int64_t a, int64_t b, int64_t cc) { return size_t((a * nb[1] + b) * nb[2] + cc); };
    std::vector<uint8_t> mask(static_cast<size_t>(NB)), region(static_cast<size_t>(NB), 0);
    for (int64_t i = 0; i < NB; i++) mask[size_t(i)] = above ? high[size_t(i)] >= top_level : high[size_t(i)] <= top_level;
    const size_t cb = bi(c[0] / f, c[1] / f, c[2] / f);
    if (!mask[cb]) return std::nullopt;
    region[cb] = 1;
    auto grow = [&](const std::vector<uint8_t>& r) {
        std::vector<uint8_t> g = r;
        for (int64_t a = 0; a < nb[0]; a++)
            for (int64_t b = 0; b < nb[1]; b++)
                for (int64_t cc = 0; cc < nb[2]; cc++) {
                    if (r[bi(a, b, cc)]) continue;
                    bool on = (a > 0 && r[bi(a - 1, b, cc)]) || (a + 1 < nb[0] && r[bi(a + 1, b, cc)]) ||
                              (b > 0 && r[bi(a, b - 1, cc)]) || (b + 1 < nb[1] && r[bi(a, b + 1, cc)]) ||
                              (cc > 0 && r[bi(a, b, cc - 1)]) || (cc + 1 < nb[2] && r[bi(a, b, cc + 1)]);
                    if (on) g[bi(a, b, cc)] = 1;
                }
        return g;
    };
    // the centre's block's face-joined component within the mask (a breadth-first flood), then one block more
    std::vector<int64_t> todo{int64_t(cb)};
    while (!todo.empty()) {
        const int64_t at = todo.back();
        todo.pop_back();
        const int64_t a = at / (nb[1] * nb[2]), b = (at / nb[2]) % nb[1], cc = at % nb[2];
        auto visit = [&](int64_t x, int64_t y, int64_t z) {
            if (x < 0 || y < 0 || z < 0 || x >= nb[0] || y >= nb[1] || z >= nb[2]) return;
            const size_t i = bi(x, y, z);
            if (region[i] || !mask[i]) return;
            region[i] = 1;
            todo.push_back(int64_t(i));
        };
        visit(a - 1, b, cc), visit(a + 1, b, cc), visit(a, b - 1, cc), visit(a, b + 1, cc), visit(a, b, cc - 1),
            visit(a, b, cc + 1);
    }
    bool open = false;
    for (int64_t a = 0; a < nb[0] && !open; a++)
        for (int64_t b = 0; b < nb[1] && !open; b++)
            for (int64_t cc = 0; cc < nb[2]; cc++)
                if (region[bi(a, b, cc)] && (a == 0 || b == 0 || cc == 0 || a == nb[0] - 1 || b == nb[1] - 1 || cc == nb[2] - 1)) {
                    open = true;
                    break;
                }
    region = grow(region);
    BasinBlocks r;
    r.open = open;
    r.region = std::move(region);
    r.nb = nb;
    r.f = f;
    r.top_level = top_level;
    return r;
}

std::optional<double> void_edge(const Prepared& p, const V3& centre, double radius, bool above) {
    if (!(std::isfinite(radius) && radius > 0) || !p.q) return std::nullopt;
    const auto& q = *p.q;
    const auto m = p.shape;
    std::array<double, 3> c{}, rad{};
    std::array<int64_t, 3> a0{}, a1{};
    for (int a = 0; a < 3; a++) {
        const size_t A = size_t(a);
        const double cell = (p.hi[A] - p.lo[A]) / double(m[A]);
        c[A] = (centre[A] - p.lo[A]) / cell;
        if (!(c[A] >= 0 && c[A] <= double(m[A]))) return std::nullopt;
        rad[A] = std::max(kVoidEdgeShare * radius / cell, 1.0);
        a0[A] = std::clamp<int64_t>(int64_t(std::floor(c[A] - rad[A])), 0, m[A] - 1);
        a1[A] = std::clamp<int64_t>(int64_t(std::ceil(c[A] + rad[A])) + 1, 1, m[A]);
    }
    int best = -1;
    for (int64_t i = a0[0]; i < a1[0]; i++)
        for (int64_t j = a0[1]; j < a1[1]; j++)
            for (int64_t k = a0[2]; k < a1[2]; k++) {
                const double di = (double(i) + 0.5 - c[0]) / rad[0], dj = (double(j) + 0.5 - c[1]) / rad[1],
                             dk = (double(k) + 0.5 - c[2]) / rad[2];
                if (di * di + dj * dj + dk * dk > 1.0) continue;
                const int v = q[size_t((i * m[1] + j) * m[2] + k)];
                if (v == 0) continue;
                if (best < 0 || (above ? v > best : v < best)) best = v;
            }
    if (best < 0) return std::nullopt;
    return p.levels[size_t(best)];
}

std::optional<std::vector<uint8_t>> basin(const Prepared& p, const V3& centre, double top) {
    const auto bb = basin_blocks(p, centre, top);
    if (!bb) return std::nullopt;
    const auto& q = *p.q;
    const auto m = p.shape;
    const auto& region = bb->region;
    const auto nb = bb->nb;
    const int64_t f = bb->f;
    const int top_level = bb->top_level;
    auto bi = [&](int64_t a, int64_t b, int64_t cc) { return size_t((a * nb[1] + b) * nb[2] + cc); };
    std::vector<uint8_t> out(q.size());
    for (int64_t i = 0; i < m[0]; i++)
        for (int64_t j = 0; j < m[1]; j++)
            for (int64_t k = 0; k < m[2]; k++) {
                const size_t at = size_t((i * m[1] + j) * m[2] + k);
                const uint8_t v = q[at];
                out[at] = region[bi(std::min(i / f, nb[0] - 1), std::min(j / f, nb[1] - 1), std::min(k / f, nb[2] - 1))] &&
                          v <= top_level && v > 0;
            }
    return out;
}

namespace {
// contours.band: a tent of half-width 2 x half about 'value', the nearest level always 1, level 0 never
std::vector<double> band(const std::vector<double>& shown, double value, double half) {
    std::vector<double> w(shown.size(), 0.0);
    for (size_t i = 0; i < shown.size(); i++) {
        const double x = std::clamp(1.0 - std::abs(shown[i] - value) / std::max(2.0 * half, 1e-30), 0.0, 1.0);
        w[i] = std::isfinite(x) ? x : 0.0;
    }
    size_t near = 0;
    double best = kInf;
    for (size_t i = 1; i < shown.size(); i++)
        if (std::isfinite(shown[i]) && std::abs(shown[i] - value) < best) best = std::abs(shown[i] - value), near = i;
    if (near == 0 && shown.size() > 1) near = 1;
    w[near] = 1.0;
    w[0] = 0.0;
    return w;
}
}  // namespace

std::pair<std::vector<double>, std::vector<std::array<double, 3>>> shell_weights(const std::vector<double>& levels,
                                                                                 const std::vector<Shell>& shells,
                                                                                 bool symmetric) {
    std::vector<double> a(levels.size());
    for (size_t i = 0; i < levels.size(); i++) a[i] = symmetric ? std::abs(levels[i]) : levels[i];
    std::vector<double> alpha(levels.size(), 0.0);
    std::vector<std::array<double, 3>> rgb(levels.size(), {0, 0, 0});
    for (const Shell& s : shells) {
        const auto b = band(a, s.value, s.half);
        for (size_t i = 0; i < levels.size(); i++) {
            const double sa = s.opacity * b[i];
            if (sa > alpha[i]) alpha[i] = sa, rgb[i] = {s.r / 255.0, s.g / 255.0, s.b / 255.0};
        }
    }
    return {alpha, rgb};
}

std::shared_ptr<const Prepared> shells_within(const std::shared_ptr<const Prepared>& p, const std::vector<uint8_t>& region,
                                              const std::vector<Shell>& shells, bool symmetric) {
    const auto [w, rgb] = shell_weights(p->levels, shells, symmetric);
    (void)rgb;
    std::vector<int> free;
    bool any = false;
    for (int l = 0; l < kLevels; l++) {
        if (w[size_t(l)] > 0) any = true;
        else if (l >= 1) free.push_back(l);
    }
    if (!any || free.empty()) return p;
    std::array<uint8_t, kLevels> to{};
    for (int l = 0; l < kLevels; l++) {
        to[size_t(l)] = uint8_t(l);
        if (w[size_t(l)] > 0) {
            int best = free[0];
            for (int f : free)
                if (std::abs(f - l) < std::abs(best - l)) best = f;
            to[size_t(l)] = uint8_t(best);
        }
    }
    auto out = std::make_shared<Prepared>(*p);
    const auto& q = *p->q;
    auto q2 = std::make_shared<std::vector<uint8_t>>(q.size());
    for (size_t i = 0; i < q.size(); i++) (*q2)[i] = region[i] ? q[i] : to[q[i]];
    out->q = q2;
    out->slopes = nullptr;
    out->key = p->key.empty() ? "" : p->key + "|within";
    if (p->coarse) {
        const auto& qc = *p->coarse;
        const auto cs = p->coarse_shape;
        std::array<std::vector<int64_t>, 3> near;
        for (int a = 0; a < 3; a++)
            for (int64_t i = 0; i < cs[size_t(a)]; i++)
                near[size_t(a)].push_back(std::min(int64_t((double(i) + 0.5) * double(p->shape[size_t(a)]) / double(cs[size_t(a)])),
                                                   p->shape[size_t(a)] - 1));
        auto qc2 = std::make_shared<std::vector<uint8_t>>(qc.size());
        for (int64_t i = 0; i < cs[0]; i++)
            for (int64_t j = 0; j < cs[1]; j++)
                for (int64_t k = 0; k < cs[2]; k++) {
                    const size_t at = size_t((i * cs[1] + j) * cs[2] + k);
                    const size_t f = size_t((near[0][size_t(i)] * p->shape[1] + near[1][size_t(j)]) * p->shape[2] + near[2][size_t(k)]);
                    (*qc2)[at] = region[f] ? qc[at] : to[qc[at]];
                }
        out->coarse = qc2;
    }
    return out;
}

namespace {
// each level's straight colour (0..1) and a reference cell's opacity: transfer's table before the exponent
void level_colours(const std::vector<double>& levels, double lo, double hi, double opacity,
                   const std::vector<std::array<uint8_t, 3>>& colours, bool symmetric, double gamma,
                   const std::vector<Shell>& shells, std::vector<double>& alpha, std::vector<std::array<double, 3>>& rgb) {
    const size_t n = levels.size();
    const double span = hi > lo ? hi - lo : 1.0;
    alpha.assign(n, 0.0);
    rgb.assign(n, {0.0, 0.0, 0.0});
    const double top = std::max(std::abs(hi), 1e-30);
    for (size_t i = 0; i < n; i++) {
        const double v = levels[i];
        const double a = symmetric ? std::abs(v) : v;
        const double t = (a - lo) / span;
        double al = std::isfinite(t) && t >= 0.0 ? opacity_curve(t, gamma) * opacity : 0.0;
        alpha[i] = std::clamp(al, 0.0, 1.0);
        double c;
        if (symmetric) {
            c = std::clamp((v + top) / (2.0 * top), 0.0, 1.0);
        } else {
            double x = (v - lo) / span;
            if (std::isnan(x) || x == -kInf) x = 0.0;
            else if (x == kInf) x = std::numeric_limits<double>::max();
            c = std::clamp(x, 0.0, 1.0);
        }
        if (std::isnan(c)) c = 0.0;
        const auto& col = colours[size_t(std::nearbyint(c * 255.0))];
        rgb[i] = {col[0] / 255.0, col[1] / 255.0, col[2] / 255.0};
    }
    if (!shells.empty()) {
        const auto [sa, srgb] = shell_weights(levels, shells, symmetric);
        for (size_t i = 0; i < n; i++) {
            const double both = sa[i] + alpha[i] * (1.0 - sa[i]);
            if (both > 0)
                for (int k = 0; k < 3; k++)
                    rgb[i][size_t(k)] = (srgb[i][size_t(k)] * sa[i] + rgb[i][size_t(k)] * (alpha[i] * (1.0 - sa[i]))) / both;
            alpha[i] = std::clamp(both, 0.0, 1.0);
        }
    }
    if (n) alpha[0] = 0.0;
}
}  // namespace

std::vector<std::array<uint16_t, 4>> transfer(const std::vector<double>& levels, double lo, double hi, double opacity,
                                              double exponent, const std::vector<std::array<uint8_t, 3>>& colours,
                                              bool symmetric, double gamma, const std::vector<Shell>& shells) {
    const size_t n = levels.size();
    std::vector<double> alpha;
    std::vector<std::array<double, 3>> rgb;
    level_colours(levels, lo, hi, opacity, colours, symmetric, gamma, shells, alpha, rgb);
    std::vector<std::array<uint16_t, 4>> out(n);
    const double ex = std::max(exponent, 1e-6);
    for (size_t i = 0; i < n; i++) {
        double a = 1.0 - std::pow(1.0 - alpha[i], ex);
        if (i == 0) a = 0.0;
        for (int k = 0; k < 3; k++) out[i][size_t(k)] = uint16_t(std::nearbyint(rgb[i][size_t(k)] * a * 65535.0));
        out[i][3] = uint16_t(std::nearbyint(a * 65535.0));
    }
    return out;
}

std::pair<double, double> default_range(const Prepared& p, const std::string& name, bool symmetric) {
    const auto& lv = p.levels;
    double hi = percentile_level(p.counts, lv, 99.9), lo;
    if (name == "density" && p.log) {
        lo = hi > 0.0 ? 0.0 : percentile_level(p.counts, lv, 70.0);
    } else if (symmetric) {
        const double top = std::max(std::abs(lv[1]), std::abs(lv.back()));
        return {0.3 * top, 0.9 * top};
    } else {
        lo = percentile_level(p.counts, lv, 70.0);
    }
    if (!(hi > lo)) hi = lv.back() > lo ? lv.back() : lo + 1.0;
    return {lo, hi};
}

double visible_fraction(const Prepared& p, double lo, bool symmetric) {
    double total = 0, shown = 0;
    for (int l = 1; l < kLevels; l++) {
        const double c = double(p.counts[size_t(l)]);
        total += c;
        const double a = symmetric ? std::abs(p.levels[size_t(l)]) : p.levels[size_t(l)];
        if (a >= lo) shown += c;
    }
    return total > 0 ? shown / total : 0.0;
}

double share_above(const Prepared& p, double lo, bool symmetric) {
    if (p.spread.empty()) return 0.0;
    const double all = cells_in(p.spread), at = p.log ? std::pow(10.0, lo) : lo;
    // the cells of one sign that lie further from 0 than 'size' ('with': or at it), evenly spread within a piece
    auto beyond = [&](size_t sign, double size, bool with) {
        const float f = float(size);
        if (!std::isfinite(f)) return 0.0;
        const uint32_t b = std::bit_cast<uint32_t>(f) & 0x7fffffffu;
        const size_t j = sign + (b >> 16);
        const double into = double(b & 0xffffu) / 65536.0;
        double n = double(p.spread[2 * j + 1]) * (1.0 - into) + (with && into == 0 ? double(p.spread[2 * j]) : 0.0);
        for (size_t k = 2 * (j + 1); k < 2 * (sign + kPiecesFinite); k++) n += double(p.spread[k]);
        return n;
    };
    const double n = symmetric ? beyond(0, at, false) + beyond(kSign, at, false)
                     : at < 0  ? all - beyond(kSign, -at, true)
                               : beyond(0, at, false);
    return all > 0 ? n / all : 0.0;
}

std::pair<int, int> clear_levels(const std::vector<std::array<uint16_t, 4>>& lut) {
    std::pair<int, int> best{256, 256};
    int start = -1;
    const int n = int(lut.size());
    for (int i = 1; i <= n; i++) {
        if (i < n && lut[size_t(i)][3] == 0) {
            if (start < 0) start = i;
        } else if (start >= 0) {
            if (best.first == 256 || i - 1 - start > best.second - best.first) best = {start, i - 1};
            start = -1;
        }
    }
    return best;
}

// ------------------------------------------------------------------------------------------------- the GPU's side
std::vector<uint8_t> occupancy(const uint8_t* q, const std::array<int64_t, 3>& m, std::array<int64_t, 3>& nb, int B) {
    for (int a = 0; a < 3; a++) nb[size_t(a)] = (m[size_t(a)] + B - 1) / B;
    // separable: along axis 1 (whole lines at a time), then 2, then 0, each block widened by a cell at either end; min
    // over (level - 1) mod 256
    auto lo_hi = [&](int64_t b, int64_t len) { return std::pair<int64_t, int64_t>{std::max<int64_t>(0, b * B - 1), std::min(len, b * B + B + 1)}; };
    std::vector<uint8_t> mx1(static_cast<size_t>(m[0] * nb[1] * nb[2])), mn1(mx1.size());
    parallel_for(m[0], [&](int64_t i) {
        std::vector<uint8_t> most(static_cast<size_t>(m[2])), least(most.size());
        for (int64_t b1 = 0; b1 < nb[1]; b1++) {
            const auto [j0, j1] = lo_hi(b1, m[1]);
            std::fill(most.begin(), most.end(), uint8_t(0)), std::fill(least.begin(), least.end(), uint8_t(255));
            for (int64_t j = j0; j < j1; j++) {
                const uint8_t* row = q + (i * m[1] + j) * m[2];
                uint8_t *a = most.data(), *c = least.data();
                for (int64_t k = 0; k < m[2]; k++) a[k] = std::max(a[k], row[k]), c[k] = std::min(c[k], uint8_t(row[k] - 1));
            }
            for (int64_t b2 = 0; b2 < nb[2]; b2++) {
                const auto [k0, k1] = lo_hi(b2, m[2]);
                uint8_t a = 0, c = 255;
                for (int64_t k = k0; k < k1; k++) a = std::max(a, most[size_t(k)]), c = std::min(c, least[size_t(k)]);
                mx1[size_t((i * nb[1] + b1) * nb[2] + b2)] = a, mn1[size_t((i * nb[1] + b1) * nb[2] + b2)] = c;
            }
        }
    });
    std::vector<uint8_t> out(static_cast<size_t>(nb[0] * nb[1] * nb[2] * 2));
    const int64_t per = nb[1] * nb[2];
    parallel_for(nb[0], [&](int64_t b0) {
        const auto [i0, i1] = lo_hi(b0, m[0]);
        std::vector<uint8_t> most(static_cast<size_t>(per), 0), least(most.size(), 255);
        for (int64_t i = i0; i < i1; i++) {
            const uint8_t *x = mx1.data() + i * per, *y = mn1.data() + i * per;
            uint8_t *a = most.data(), *c = least.data();
            for (int64_t b = 0; b < per; b++) a[b] = std::max(a[b], x[b]), c[b] = std::min(c[b], y[b]);
        }
        uint8_t* o = out.data() + b0 * per * 2;
        for (int64_t b = 0; b < per; b++) o[2 * b] = most[size_t(b)], o[2 * b + 1] = uint8_t(least[size_t(b)] + 1);
    });
    return out;
}

std::array<int64_t, 3> mip_shape(const std::array<int64_t, 3>& s) {
    return {(s[0] + 1) / 2, (s[1] + 1) / 2, (s[2] + 1) / 2};
}

std::vector<uint8_t> mip_levels(const Prepared& p, Progress* progress) {
    const auto m = p.shape;
    const auto hs = mip_shape(m);
    std::array<std::vector<int64_t>, 3> e;
    for (int a = 0; a < 3; a++) e[size_t(a)] = block_edges(m[size_t(a)], (m[size_t(a)] + 1) / 2);
    std::array<double, kLevels> vt{};
    for (int l = 0; l < kLevels; l++) vt[size_t(l)] = p.log ? std::pow(10.0, p.levels[size_t(l)]) : p.levels[size_t(l)];
    vt[0] = NAN;
    std::vector<uint8_t> out(static_cast<size_t>(hs[0] * hs[1] * hs[2]));
    const auto& q = *p.q;
    std::optional<LogLevels<double>> look;
    if (p.log)
        look.emplace(std::numeric_limits<double>::min(), [&](double mean) {
            uint8_t l;
            double y = std::log10(mean);
            quantize_t<double>(&y, 1, p.qrange, &l);
            return l;
        });
    if (look && !look->ok()) look.reset();
    const auto spaced = p.fitted ? std::make_unique<SpacedLevels>(p.levels) : nullptr;
    parallel_for(hs[0], [&](int64_t j) {
        std::vector<double> row(static_cast<size_t>(m[2])), sums(static_cast<size_t>(hs[1] * hs[2])), acc(sums.size());
        LineBlocks blocks(e[1], e[2]);
        const int64_t r0 = e[0][size_t(j)], r1 = e[0][size_t(j + 1)];
        for (int64_t r = r0; r < r1; r++) {
            blocks.sum([&](int64_t i) {
                const uint8_t* l = q.data() + (r * m[1] + i) * m[2];
                for (int64_t k = 0; k < m[2]; k++) row[size_t(k)] = vt[l[k]];
                return row.data();
            }, sums.data());
            for (size_t i = 0; i < sums.size(); i++) acc[i] = r == r0 ? sums[i] : acc[i] + sums[i];
        }
        std::vector<double> s(sums.size());
        for (int64_t a = 0; a < hs[1]; a++)
            for (int64_t b = 0; b < hs[2]; b++) {
                const double cnt = double(r1 - r0) * double(e[1][size_t(a + 1)] - e[1][size_t(a)]) * double(e[2][size_t(b + 1)] - e[2][size_t(b)]);
                const double mean = acc[size_t(a * hs[2] + b)] / cnt;
                if (look && mean >= std::numeric_limits<double>::min()) {
                    out[size_t((j * hs[1] + a) * hs[2] + b)] = look->level(mean);
                    continue;
                }
                if (spaced) {
                    out[size_t((j * hs[1] + a) * hs[2] + b)] = spaced->level(float(mean));
                    continue;
                }
                s[size_t(a * hs[2] + b)] = p.log ? std::log10(mean) : mean;
                if (look) quantize_t<double>(&s[size_t(a * hs[2] + b)], 1, p.qrange, &out[size_t((j * hs[1] + a) * hs[2] + b)]);
            }
        if (!look && !spaced) quantize_t<double>(s.data(), int64_t(s.size()), p.qrange, out.data() + j * hs[1] * hs[2]);
    }, progress);
    return out;
}

Geometry geometry(const view3d::Camera& cam, const V3& lo, const V3& hi, const std::array<int64_t, 3>& shape) {
    V3 d;
    for (int a = 0; a < 3; a++) d[size_t(a)] = (hi[size_t(a)] - lo[size_t(a)]) / double(shape[size_t(a)]);
    const auto R = cam.R();
    const double s = cam.scale, W = 0.5 * cam.width, H = 0.5 * cam.height;
    Geometry g;
    for (int a = 0; a < 3; a++) {
        const size_t A = size_t(a);
        g.q0[A] = (cam.target[A] - W * R[0][A] / s + H * R[1][A] / s - lo[A]) / d[A];
        g.qx[A] = R[0][A] / (s * d[A]);
        g.qy[A] = -R[1][A] / (s * d[A]);
    }
    g.persp = cam.perspective;
    if (cam.perspective) {
        const V3 e = cam.eye();
        for (int a = 0; a < 3; a++) g.eye[size_t(a)] = (e[size_t(a)] - lo[size_t(a)]) / d[size_t(a)];
    } else {
        for (int a = 0; a < 3; a++) g.dir[size_t(a)] = -R[2][size_t(a)] / d[size_t(a)];
    }
    return g;
}

// ------------------------------------------------------------------------------------------------ the ray-march
MarchTable march_table(const std::vector<double>& levels, double lo, double hi, double opacity,
                       const std::vector<std::array<uint8_t, 3>>& colours, bool symmetric, double gamma,
                       const std::vector<Shell>& shells) {
    std::vector<double> alpha;
    std::vector<std::array<double, 3>> rgb;
    level_colours(levels, lo, hi, opacity, colours, symmetric, gamma, shells, alpha, rgb);
    MarchTable t;
    t.rgba.resize(levels.size());
    for (size_t i = 0; i < levels.size(); i++)
        t.rgba[i] = {float(rgb[i][0]), float(rgb[i][1]), float(rgb[i][2]), float(alpha[i])};
    int start = -1;
    const int n = int(t.rgba.size());
    for (int i = 1; i <= n; i++) {                   // clear_levels on the exact opacities
        if (i < n && t.rgba[size_t(i)][3] == 0.0f) {
            if (start < 0) start = i;
        } else if (start >= 0) {
            if (t.c0 == 256 || i - 1 - start > t.c1 - t.c0) t.c0 = start, t.c1 = i - 1;
            start = -1;
        }
    }
    return t;
}

MarchParams march_params(const view3d::Camera& cam, const V3& lo, const V3& hi, const std::array<int64_t, 3>& shape,
                         int width, int height, const MarchTable& table, bool masked, bool shade, bool jitter,
                         const Surfaces* surfaces) {
    MarchParams p;
    p.g = geometry(cam, lo, hi, shape);
    p.shape = shape;
    for (int a = 0; a < 3; a++) {
        p.nb[size_t(a)] = (shape[size_t(a)] + p.B - 1) / p.B;
        p.cell[size_t(a)] = (hi[size_t(a)] - lo[size_t(a)]) / double(shape[size_t(a)]);
    }
    p.step = std::min({p.cell[0], p.cell[1], p.cell[2]});
    const double ref = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}) / kRefCells;
    p.k = ref > 0 ? p.step / ref : 1.0;
    p.pxs[0] = double(cam.width) / std::max(width, 1);
    p.pxs[1] = double(cam.height) / std::max(height, 1);
    p.c0 = table.c0, p.c1 = table.c1;
    p.masked = masked, p.shade = shade, p.jitter = jitter;
    if (surfaces) {
        for (const auto& sf : surfaces->list)
            if (int(p.surfaces.size()) < kMaxSurfaces) p.surfaces.push_back(sf);
        if (!surfaces->region.empty() && surfaces->region_f > 0 && surfaces->full_shape[0] > 0) {
            p.region_f = surfaces->region_f * double(shape[0]) / double(surfaces->full_shape[0]);
            p.region_nb = surfaces->region_nb;
        }
    }
    return p;
}

std::optional<float> level_position(const std::vector<double>& levels, double value) {
    if (levels.size() < 3 || !std::isfinite(value)) return std::nullopt;
    const size_t n = levels.size();
    if (!(value >= levels[1] && value <= levels[n - 1])) return std::nullopt;
    for (size_t i = 1; i + 1 < n; i++)
        if (value <= levels[i + 1]) {
            const double d = levels[i + 1] - levels[i];
            return float(double(i) + (d > 0 ? (value - levels[i]) / d : 0.0));
        }
    return float(n - 1);
}

uint32_t march_hash(uint32_t x, uint32_t y) {
    uint32_t h = (x * 73856093u) ^ (y * 19349663u);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

namespace {
struct Marcher {                             // the shader's steps, float32
    const uint8_t* q;
    int64_t m[3];
    bool masked;
    float level(const float P[3], float& g) const {
        int64_t i[3][2];
        float w[3];
        for (int a = 0; a < 3; a++) {
            const float f = P[a] - 0.5f, fl = std::floor(f);
            w[a] = f - fl;
            const int64_t i0 = int64_t(fl);
            i[a][0] = std::clamp<int64_t>(i0, 0, m[a] - 1);
            i[a][1] = std::clamp<int64_t>(i0 + 1, 0, m[a] - 1);
        }
        float r = 0, gs = 0;
        for (int c = 0; c < 8; c++) {
            const int b0 = (c >> 2) & 1, b1 = (c >> 1) & 1, b2 = c & 1;
            const float wt = (b0 ? w[0] : 1 - w[0]) * (b1 ? w[1] : 1 - w[1]) * (b2 ? w[2] : 1 - w[2]);
            const uint8_t l = q[(i[0][b0] * m[1] + i[1][b1]) * m[2] + i[2][b2]];
            r += wt * float(l);
            if (l) gs += wt;
        }
        g = masked ? gs : 1.0f;
        return g > 0.002f ? std::clamp(r / g, 0.0f, 255.0f) : 0.0f;
    }
};
}  // namespace

std::vector<float> raymarch_cpu(const uint8_t* q, const std::vector<uint8_t>& occ, const MarchTable& table,
                                const MarchParams& p, int width, int height, Progress* progress,
                                const std::vector<uint8_t>* region) {
    std::vector<float> out(static_cast<size_t>(width) * size_t(height) * 4, 0.0f);
    const Marcher mr{q, {p.shape[0], p.shape[1], p.shape[2]}, p.masked};
    const float m[3] = {float(p.shape[0]), float(p.shape[1]), float(p.shape[2])};
    const float cell[3] = {float(p.cell[0]), float(p.cell[1]), float(p.cell[2])};
    const float B = float(p.B), k = float(p.k), c0 = float(p.c0), c1 = float(p.c1), done = float(p.done);
    const int64_t nb[3] = {p.nb[0], p.nb[1], p.nb[2]};
    float q0[3], qx[3], qy[3], eye[3];
    for (int a = 0; a < 3; a++)
        q0[a] = float(p.g.q0[size_t(a)]), qx[a] = float(p.g.qx[size_t(a)]), qy[a] = float(p.g.qy[size_t(a)]),
        eye[a] = float(p.g.persp ? p.g.eye[size_t(a)] : p.g.dir[size_t(a)]);
    const auto& T = table.rgba;
    const int ns = int(std::min<size_t>(p.surfaces.size(), kMaxSurfaces));
    float sl[kMaxSurfaces] = {};
    for (int j = 0; j < ns; j++) sl[j] = p.surfaces[size_t(j)].level;
    const float rf = region && !region->empty() && p.region_f > 0 ? float(p.region_f) : 0.0f;
    parallel_for(height, [&](int64_t row) {
        for (int col = 0; col < width; col++) {
            float* px = &out[(size_t(row) * size_t(width) + size_t(col)) * 4];
            const float x = (float(col) + 0.5f) * float(p.pxs[0]), y = (float(row) + 0.5f) * float(p.pxs[1]);
            float O[3], D[3];
            for (int a = 0; a < 3; a++) {
                const float Q = q0[a] + x * qx[a] + y * qy[a];
                O[a] = p.g.persp ? eye[a] : Q;
                D[a] = p.g.persp ? Q - eye[a] : eye[a];
            }
            float t0 = p.g.persp ? 0.0f : -3.0e38f, t1 = 3.0e38f;
            bool miss = false;
            for (int b = 0; b < 3; b++) {
                if (std::abs(D[b]) < 1e-30f) {
                    if (O[b] < 0.0f || O[b] > m[b]) miss = true;
                } else {
                    const float u = -O[b] / D[b], v = (m[b] - O[b]) / D[b];
                    t0 = std::max(t0, std::min(u, v));
                    t1 = std::min(t1, std::max(u, v));
                }
            }
            if (miss || !(t0 < t1)) continue;
            const float Dp[3] = {D[0] * cell[0], D[1] * cell[1], D[2] * cell[2]};
            const float len = std::sqrt(Dp[0] * Dp[0] + Dp[1] * Dp[1] + Dp[2] * Dp[2]);
            if (!(len > 0.0f)) continue;
            const float dt = float(p.step) / len;
            const float jit = p.jitter ? float(march_hash(uint32_t(col), uint32_t(row)) >> 8) * (1.0f / 16777216.0f) : 0.0f;
            const int n0 = int(std::ceil(t0 / dt - jit)), n1 = int(std::floor(t1 / dt - jit));
            const float L[3] = {Dp[0] / len, Dp[1] / len, Dp[2] / len};
            int64_t cur[3] = {-1, -1, -1};
            float acc[4] = {0, 0, 0, 0};
            bool have = false;                       // the last valid sample (a surface crossing's start)
            float lp = 0.0f, Pp[3] = {0, 0, 0};
            int nDet = 0, nDrop = 0, nSmp = 0;       // p.debug's counts
            for (int n = n0; n <= n1; ++n) {
                const float t = (float(n) + jit) * dt;
                const float P[3] = {O[0] + t * D[0], O[1] + t * D[1], O[2] + t * D[2]};
                int64_t b[3];
                for (int a = 0; a < 3; a++) b[a] = std::clamp<int64_t>(int64_t(std::floor(P[a] / B)), 0, nb[a] - 1);
                if (b[0] != cur[0] || b[1] != cur[1] || b[2] != cur[2]) {
                    cur[0] = b[0], cur[1] = b[1], cur[2] = b[2];
                    const size_t at = size_t((b[0] * nb[1] + b[1]) * nb[2] + b[2]) * 2;
                    const float mx = float(occ[at]), mn = float(occ[at + 1]);
                    bool straddle = false;           // a surface's value within the block's levels: not skipped
                    for (int j = 0; j < ns; j++) straddle = straddle || (sl[j] >= mn - 1.0f && sl[j] <= mx + 1.0f);
                    if (mx < 0.5f) have = false;     // no value in it: no crossing across it
                    if (mx < 0.5f || (mn >= c0 - 0.5f && mx <= c1 + 0.5f && !straddle)) {   // only clear levels: past it
                        float tx = 3.0e38f;
                        for (int a = 0; a < 3; a++) {
                            if (std::abs(D[a]) <= 1e-30f) continue;
                            const float face = D[a] > 0.0f ? std::min(float(b[a] + 1) * B, m[a]) : float(b[a]) * B;
                            tx = std::min(tx, (face - O[a]) / D[a]);
                        }
                        n = std::max(n + 1, int(std::ceil(tx / dt - jit))) - 1;
                        continue;
                    }
                }
                float g;
                const float lv = mr.level(P, g);
                nSmp++;
                if (g <= 0.002f) {
                    have = false;
                    continue;
                }
                if (ns > 0 && have) {                // choice 49: the surfaces crossed since the last sample, in order
                    float lastf = -1.0f;
                    for (int it = 0; it < ns; it++) {
                        float best = 2.0f;
                        int bj = -1;
                        for (int j = 0; j < ns; j++) {
                            const float s0 = sl[j];
                            if ((lp - s0) * (lv - s0) < 0.0f) {
                                const float f = (s0 - lp) / (lv - lp);
                                if (f > lastf && f < best) best = f, bj = j;
                            }
                        }
                        if (bj < 0) break;
                        lastf = best;
                        nDet++;
                        const float s0 = sl[bj];
                        float fa = 0.0f, fb = 1.0f, va = lp - s0, vb = lv - s0;
                        for (int r = 0; r < kBisect; r++) {
                            const float fm = 0.5f * (fa + fb);
                            float Pm[3], gm;
                            for (int a = 0; a < 3; a++) Pm[a] = Pp[a] + fm * (P[a] - Pp[a]);
                            const float vm = mr.level(Pm, gm) - s0;
                            if (gm <= 0.002f) break;
                            if (va * vm <= 0.0f) fb = fm, vb = vm;
                            else fa = fm, va = vm;
                        }
                        const float fc = va != vb ? fa + (fb - fa) * (va / (va - vb)) : 0.5f * (fa + fb);
                        float Pc[3];
                        for (int a = 0; a < 3; a++) Pc[a] = Pp[a] + fc * (P[a] - Pp[a]);
                        if (rf > 0.0f) {             // choice 50: only inside the void's basin
                            int64_t rb[3];
                            for (int a = 0; a < 3; a++)
                                rb[a] = std::clamp<int64_t>(int64_t(std::floor(Pc[a] / rf)), 0, p.region_nb[size_t(a)] - 1);
                            if (!(*region)[size_t((rb[0] * p.region_nb[1] + rb[1]) * p.region_nb[2] + rb[2])]) {
                                nDrop++;
                                continue;
                            }
                        }
                        float gr[3], gg;
                        for (int ax = 0; ax < 3; ax++) {
                            float Pa[3] = {Pc[0], Pc[1], Pc[2]}, Pb[3] = {Pc[0], Pc[1], Pc[2]};
                            Pa[ax] += 1.0f, Pb[ax] -= 1.0f;
                            gr[ax] = (mr.level(Pa, gg) - mr.level(Pb, gg)) / cell[ax];
                        }
                        const float gl = std::sqrt(gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]);
                        const float sh = gl > 1e-6f ? 0.35f + 0.65f * std::abs((gr[0] * L[0] + gr[1] * L[1] + gr[2] * L[2]) / gl) : 1.0f;
                        const Surface& S = p.surfaces[size_t(bj)];
                        const float keep = 1.0f - acc[3];
                        for (int c = 0; c < 3; c++) acc[c] += keep * (S.rgb[c] * S.alpha * sh);
                        acc[3] += keep * S.alpha;
                    }
                    if (acc[3] >= done) break;
                }
                have = true;
                lp = lv;
                for (int a = 0; a < 3; a++) Pp[a] = P[a];
                const int i0 = int(lv), i1 = std::min(i0 + 1, 255);
                const float f = lv - float(i0);
                float e[4];
                for (int c = 0; c < 4; c++) e[c] = T[size_t(i0)][size_t(c)] + f * (T[size_t(i1)][size_t(c)] - T[size_t(i0)][size_t(c)]);
                if (e[3] <= 0.0f) continue;
                float a = e[3] >= 1.0f ? 1.0f : 1.0f - std::pow(1.0f - e[3], k);
                float sh = 1.0f;
                if (p.shade) {                       // choice 47: the level's gradient (per Mpc) against the ray
                    float gr[3], gg;
                    for (int ax = 0; ax < 3; ax++) {
                        float Pp[3] = {P[0], P[1], P[2]}, Pm[3] = {P[0], P[1], P[2]};
                        Pp[ax] += 1.0f, Pm[ax] -= 1.0f;
                        gr[ax] = (mr.level(Pp, gg) - mr.level(Pm, gg)) / cell[ax];
                    }
                    const float gl = std::sqrt(gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]);
                    if (gl > 1e-6f) sh = 0.35f + 0.65f * std::abs((gr[0] * L[0] + gr[1] * L[1] + gr[2] * L[2]) / gl);
                }
                const float keep = 1.0f - acc[3];
                for (int c = 0; c < 3; c++) acc[c] += keep * (e[c] * a * sh * g);
                acc[3] += keep * (a * g);
                if (acc[3] >= done) break;
            }
            if (p.debug) {
                px[0] = float(std::min(nDet, 255)) / 255.0f, px[1] = float(std::min(nDrop, 255)) / 255.0f;
                px[2] = float(nSmp % 256) / 255.0f, px[3] = 1.0f;
            } else {
                for (int c = 0; c < 4; c++) px[c] = acc[c];
            }
        }
    }, progress, true);
    return out;
}

// ---------------------------------------------------------------------------------------- the slices on the screen
std::pair<int, V3> slice_axis(const view3d::Camera& cam, const V3& lo, const V3& hi,
                              const std::optional<std::array<int64_t, 3>>& shape) {
    const V3 t = cam.toward();
    const V3 ray{-t[0], -t[1], -t[2]};
    V3 score;
    for (int a = 0; a < 3; a++) {
        const double cell = cam.perspective && shape ? (hi[size_t(a)] - lo[size_t(a)]) / double((*shape)[size_t(a)]) : 1.0;
        score[size_t(a)] = std::abs(t[size_t(a)]) / cell;
    }
    int best = 0;
    for (int a = 1; a < 3; a++)
        if (score[size_t(a)] > score[size_t(best)]) best = a;
    return {best, ray};
}

namespace {
struct Transforms {
    std::vector<view3d::T9> T;
    std::array<int, 2> size{0, 0};
    std::vector<bool> ahead;
};
Transforms slice_transforms(const view3d::Camera& cam, const V3& lo, const V3& cell, const std::array<int64_t, 3>& shape, int a) {
    const auto r = view3d::rest_axes(a);
    const int64_t m = shape[size_t(a)];
    const auto P = cam.matrix();
    V3 ex{0, 0, 0}, ey{0, 0, 0}, step{0, 0, 0}, origin = lo;
    ex[size_t(r[1])] = cell[size_t(r[1])], ey[size_t(r[0])] = cell[size_t(r[0])], step[size_t(a)] = cell[size_t(a)];
    origin[size_t(a)] = lo[size_t(a)] + 0.5 * cell[size_t(a)];
    auto mul3 = [&](const V3& v) {
        V3 h;
        for (int i = 0; i < 3; i++) h[size_t(i)] = P[size_t(i)][0] * v[0] + P[size_t(i)][1] * v[1] + P[size_t(i)][2] * v[2];
        return h;
    };
    const V3 hx = mul3(ex), hy = mul3(ey), hs = mul3(step);
    V3 h00 = mul3(origin);
    for (int i = 0; i < 3; i++) h00[size_t(i)] += P[size_t(i)][3];
    Transforms out;
    out.size = {int(shape[size_t(r[1])]), int(shape[size_t(r[0])])};
    for (int64_t k = 0; k < m; k++) {
        view3d::T9 t{hx[0], hx[1], hx[2], hy[0], hy[1], hy[2], h00[0] + double(k) * hs[0], h00[1] + double(k) * hs[1],
                     h00[2] + double(k) * hs[2]};
        double div;
        bool ahead = true;
        if (!cam.perspective) {
            div = std::abs(t[8]);
        } else {
            const double w0 = t[8], wx = out.size[0] * hx[2], wy = out.size[1] * hy[2];
            const double far = std::max({w0, w0 + wx, w0 + wy, w0 + wx + wy});
            ahead = far > 1e-9 * cam.distance();
            div = ahead ? far : 1.0;
        }
        for (double& v : t) v /= div;
        out.T.push_back(t);
        out.ahead.push_back(ahead);
    }
    return out;
}
}  // namespace

SlicePlan slice_plan(const view3d::Camera& cam, const V3& lo, const V3& hi, const std::array<int64_t, 3>& shape) {
    V3 cell;
    double ext = 0;
    for (int a = 0; a < 3; a++) {
        cell[size_t(a)] = (hi[size_t(a)] - lo[size_t(a)]) / double(shape[size_t(a)]);
        ext = std::max(ext, hi[size_t(a)] - lo[size_t(a)]);
    }
    const auto [a, ray] = slice_axis(cam, lo, hi, shape);
    const double ref = ext / kRefCells;
    SlicePlan plan;
    plan.axis = a, plan.perspective = cam.perspective;
    plan.exponent = ref > 0 ? cell[size_t(a)] / std::max(std::abs(ray[size_t(a)]), 1e-9) / ref : 1.0;
    if (!cam.perspective) {
        const auto tr = slice_transforms(cam, lo, cell, shape, a);
        SlicePart part;
        part.axis = a, part.sign = ray[size_t(a)] > 0 ? 1 : -1;
        for (int64_t i = 0; i < shape[size_t(a)]; i++) part.order.push_back(ray[size_t(a)] > 0 ? i : shape[size_t(a)] - 1 - i);
        part.transforms = tr.T, part.size = tr.size;
        plan.parts.push_back(part);
    } else {
        const V3 e = cam.eye();
        V3 eye;
        for (int k = 0; k < 3; k++) eye[size_t(k)] = (e[size_t(k)] - lo[size_t(k)]) / cell[size_t(k)];
        const auto R = cam.R();
        V3 corner, qx, qy;
        for (int k = 0; k < 3; k++) {
            const size_t K = size_t(k);
            const double c = cam.target[K] + (-0.5 * cam.width * R[0][K] + 0.5 * cam.height * R[1][K]) / cam.scale;
            corner[K] = (c - lo[K]) / cell[K];
            qx[K] = R[0][K] / (cam.scale * cell[K]);
            qy[K] = -R[1][K] / (cam.scale * cell[K]);
        }
        plan.view = {corner, qx, qy, eye};
        plan.screen = {cam.width, cam.height};
        for (int b = 0; b < 3; b++) {
            const auto tr = slice_transforms(cam, lo, cell, shape, b);
            for (int sign : {1, -1}) {
                std::vector<int64_t> front;
                for (int64_t i = 0; i < shape[size_t(b)]; i++)
                    if (sign * (double(i) + 0.5 - eye[size_t(b)]) > 0) front.push_back(i);
                if (sign < 0) std::reverse(front.begin(), front.end());   // nearest the eye first
                if (front.empty()) continue;
                SlicePart part;
                part.axis = b, part.sign = sign;
                const double gap = double(front[0]) + 0.5 - eye[size_t(b)];
                part.first = std::pair<int64_t, double>{front[0], std::min(1.0, sign * gap)};
                for (int64_t i : front)
                    if (tr.ahead[size_t(i)]) part.order.push_back(i);
                part.transforms = tr.T, part.size = tr.size;
                plan.parts.push_back(part);
            }
        }
    }
    bool found = false;
    for (const auto& p : plan.parts)
        if (p.axis == a && p.sign == (ray[size_t(a)] > 0 ? 1 : -1)) {
            plan.order = p.order, plan.transforms = p.transforms, plan.size = p.size;
            found = true;
            break;
        }
    if (!found) {
        const auto r = view3d::rest_axes(a);
        plan.transforms.assign(static_cast<size_t>(shape[size_t(a)]), view3d::T9{});
        plan.size = {int(shape[size_t(r[1])]), int(shape[size_t(r[0])])};
    }
    return plan;
}

std::vector<int8_t> part_ids(const SlicePlan& plan, int width, int height) {
    if (!plan.perspective) return {};
    const auto& [q0, qx, qy, eye] = plan.view;
    std::vector<int8_t> out(static_cast<size_t>(width * height));
    for (int y = 0; y < height; y++) {
        const double Y = (y + 0.5) * (double(plan.screen[1]) / height);
        for (int x = 0; x < width; x++) {
            const double X = (x + 0.5) * (double(plan.screen[0]) / width);
            double D[3], A[3];
            for (int k = 0; k < 3; k++) {
                D[k] = (q0[size_t(k)] - eye[size_t(k)]) + X * qx[size_t(k)] + Y * qy[size_t(k)];
                A[k] = std::abs(D[k]);
            }
            int8_t v = A[1] >= A[2] ? int8_t(2 + (D[1] < 0)) : int8_t(4 + (D[2] < 0));
            if (A[0] >= A[1] && A[0] >= A[2]) v = int8_t(D[0] < 0);
            out[size_t(y * width + x)] = v;
        }
    }
    return out;
}

void slice_image(const uint8_t* q, const std::array<int64_t, 3>& s, int a, int64_t k, uint8_t* out) {
    const auto r = view3d::rest_axes(a);
    const int64_t n0 = s[size_t(r[0])], n1 = s[size_t(r[1])];
    std::array<int64_t, 3> st{s[1] * s[2], s[2], 1};
    const int64_t base = k * st[size_t(a)];
    for (int64_t i = 0; i < n0; i++)
        for (int64_t j = 0; j < n1; j++) out[i * n1 + j] = q[base + i * st[size_t(r[0])] + j * st[size_t(r[1])]];
}

}  // namespace lamina::explore::vol
