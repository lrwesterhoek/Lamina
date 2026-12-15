// One plane of a run's grids as the Explore map shows it: see explore_slice.h.
#include "explore_slice.h"

#include <fftw3.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <stdexcept>

#include "fieldset.h"
#include "npstats.h"
#include "numpy_ops.h"
#include "util.h"

namespace lamina::explore {

namespace fs = std::filesystem;

namespace {

// ------------------------------------------------------------------------------------------------ the cube cache
struct CubeKey {
    std::string path;
    int64_t mtime_ns = 0, size = 0;
    bool operator==(const CubeKey& o) const { return path == o.path && mtime_ns == o.mtime_ns && size == o.size; }
};
using Bytes = std::shared_ptr<const std::vector<char>>;
using Floats = std::shared_ptr<const std::vector<float>>;
using Doubles = std::shared_ptr<const std::vector<double>>;
// the cube smoothed in 3D of one field's component (grids._SMOOTH3D): the grid file's identity, the field, component,
// sigma and factor to the map's units (a scalar's depends on its run log, not on the file alone)
struct SmoothKey {
    CubeKey file;
    std::string name, component;
    double sigma = 0, factor = 1;
    bool operator==(const SmoothKey& o) const {
        return file == o.file && name == o.name && component == o.component && sigma == o.sigma && factor == o.factor;
    }
};
// a window of neighbouring z-planes of a grid not kept whole (grids._PLANE_WIN): raw bytes (n, n, w, ncomp)
struct Window {
    CubeKey key;
    int64_t w0 = 0, w = 0;
    Bytes v;
};
// the mean-field velocity gradient of a plane shown lately (grids._MF_PLANES)
struct MfKey {
    CubeKey key;
    int axis = 0;
    int64_t index = 0;
    double box = 0;
    bool operator==(const MfKey& o) const { return key == o.key && axis == o.axis && index == o.index && box == o.box; }
};
std::mutex g_lock;                                  // guards every cache below
std::list<std::pair<CubeKey, Bytes>> g_cubes;       // least recently used first
std::list<std::pair<SmoothKey, Floats>> g_smooth;   // the same budget as g_cubes, dropped after them
std::list<Window> g_windows;                        // the last two
std::list<std::pair<MfKey, Doubles>> g_mf;
bool g_capped = false;
constexpr int64_t kMfPlaneBytes = int64_t(256e6);

std::optional<CubeKey> cube_key(const std::string& path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return std::nullopt;
    std::error_code ec;
    const fs::path canon = fs::weakly_canonical(fs::absolute(path, ec), ec);
#ifdef __APPLE__
    const int64_t mt = int64_t(st.st_mtimespec.tv_sec) * 1000000000 + st.st_mtimespec.tv_nsec;
#else
    const int64_t mt = int64_t(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec;
#endif
    return CubeKey{canon.string(), mt, int64_t(st.st_size)};
}

int64_t cache_bytes() {
    if (const char* e = std::getenv("DTFE_GUI_CUBE_GB"); e && *e) {
        char* end = nullptr;
        const double gb = std::strtod(e, &end);
        if (end && end != e) return int64_t(gb * 1e9);
    }
    const long page = ::sysconf(_SC_PAGESIZE), pages = ::sysconf(_SC_PHYS_PAGES);
    const double ram = page > 0 && pages > 0 ? double(page) * double(pages) : 8e9;
    return int64_t(std::min(std::max(0.25 * ram, 1.5e9), 16.0 * double(int64_t(1) << 30)));
}
const int64_t kCacheBytes = cache_bytes();
const int64_t kEagerBytes = std::min<int64_t>(int64_t(2e9), kCacheBytes);
constexpr int64_t kRunCubeBytes = int64_t(1e9);

int64_t budget_now() { return g_capped ? std::min(kCacheBytes, kRunCubeBytes) : kCacheBytes; }

// under g_lock: the least recently used cubes dropped, the grids' own before the smoothed ones (a re-read is cheap, a
// smoothing is not), until 'nbytes' more fit in the budget both share (grids._make_room)
void make_room_locked(int64_t nbytes) {
    int64_t used = 0;
    for (const auto& e : g_cubes) used += int64_t(e.second->size());
    for (const auto& e : g_smooth) used += int64_t(e.second->size() * sizeof(float));
    const int64_t budget = budget_now();
    while (!g_cubes.empty() && used + nbytes > budget) {
        used -= int64_t(g_cubes.front().second->size());
        g_cubes.pop_front();
    }
    while (!g_smooth.empty() && used + nbytes > budget) {
        used -= int64_t(g_smooth.front().second->size() * sizeof(float));
        g_smooth.pop_front();
    }
}

std::vector<char> read_bytes(const std::string& path, int64_t offset, int64_t count) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot be read");
    in.seekg(offset);
    std::vector<char> b(static_cast<size_t>(count));
    in.read(b.data(), std::streamsize(count));
    if (in.gcount() != std::streamsize(count)) throw std::runtime_error(path + ": shorter than its grid");
    return b;
}

// the whole file, cached; null when the caller should read planes instead (grids.cached_cube)
Bytes cached_cube(const std::string& path, int64_t nbytes, std::optional<int> axis) {
    const int64_t budget = cube_budget();
    if (nbytes > budget) return nullptr;
    const auto key = cube_key(path);
    if (!key) return nullptr;
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_cubes.begin(); it != g_cubes.end(); ++it)
            if (it->first == *key) {
                g_cubes.splice(g_cubes.end(), g_cubes, it);
                return g_cubes.back().second;
            }
    }
    if (nbytes > std::min(kEagerBytes, budget) && axis && *axis < 2) return nullptr;
    auto cube = std::make_shared<const std::vector<char>>(read_bytes(path, 0, nbytes));
    std::lock_guard<std::mutex> l(g_lock);
    for (auto it = g_cubes.begin(); it != g_cubes.end(); ++it)
        if (it->first == *key) {                    // another thread read it meanwhile: one copy, theirs
            g_cubes.splice(g_cubes.end(), g_cubes, it);
            return g_cubes.back().second;
        }
    g_cubes.remove_if([&](const auto& e) { return e.first.path == key->path; });
    if (nbytes > budget_now()) return cube;        // the cap came on while this was read: use it, keep none
    make_room_locked(nbytes);
    g_cubes.emplace_back(*key, cube);
    return cube;
}

bool cube_kept(const std::string& path) {
    const auto key = cube_key(path);
    if (!key) return false;
    std::lock_guard<std::mutex> l(g_lock);
    return std::any_of(g_cubes.begin(), g_cubes.end(), [&](const auto& e) { return e.first == *key; });
}

double value_at(const char* base, int64_t i, int bytes) {
    if (bytes == 4) {
        float f;
        std::memcpy(&f, base + i * 4, 4);
        return f;
    }
    double d;
    std::memcpy(&d, base + i * 8, 8);
    return d;
}

// the plane 'index' along 'axis' of an (n, n, n, ncomp) C-order array of raw values
std::vector<double> cut(const char* base, int bytes, int64_t n, int ncomp, int axis, int64_t index) {
    std::vector<double> out(static_cast<size_t>(n * n * ncomp));
    const int64_t row = n * ncomp, layer = n * row;
    size_t o = 0;
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++) {
            const int64_t cell = axis == 0 ? index * layer + a * row + b * ncomp
                                 : axis == 1 ? a * layer + index * row + b * ncomp
                                             : a * layer + b * row + index * ncomp;
            for (int c = 0; c < ncomp; c++) out[o++] = value_at(base, cell + c, bytes);
        }
    return out;
}

// angular wave numbers of one axis (numpy's rfftfreq * 2 pi / box), the Nyquist mode zeroed
std::vector<double> half_wavenumbers(int64_t n, double box) {
    std::vector<double> k(static_cast<size_t>(n / 2 + 1));
    for (int64_t m = 0; m <= n / 2; m++) k[size_t(m)] = (2.0 * M_PI / box) * double(m);
    if (n % 2 == 0) k[size_t(n / 2)] = 0.0;
    return k;
}

constexpr long double kPiL = 3.141592653589793238462643383279502884L;    // (M_PIl is glibc-only)

// irfft(1j * k, n): the derivative's circular kernel, K[m] = -(2/n) sum_k k sin(2 pi k m / n)
std::vector<double> derivative_kernel(int64_t n, double box) {
    const auto k = half_wavenumbers(n, box);
    std::vector<double> K(static_cast<size_t>(n));
    for (int64_t m = 0; m < n; m++) {
        long double s = 0;
        for (int64_t j = 1; j <= (n - 1) / 2; j++)
            s += (long double)k[size_t(j)] * std::sin(2.0L * kPiL * (long double)((j * m) % n) / (long double)n);
        K[size_t(m)] = double(-2.0L * s / (long double)n);
    }
    return K;
}

// the derivative along one axis of a plane (rows x cols x 3), spectral: rfft, times i k, irfft (pocketfft's way)
void spectral_derivative(const std::vector<double>& plane, int64_t n, int pa, double box, std::vector<double>& out) {
    const auto k = half_wavenumbers(n, box);
    std::vector<double> line(static_cast<size_t>(n));
    fftw_complex* spec = fftw_alloc_complex(size_t(n / 2 + 1));
    static std::mutex plan_lock;
    fftw_plan fwd, inv;
    {
        std::lock_guard<std::mutex> l(plan_lock);
        fwd = fftw_plan_dft_r2c_1d(int(n), line.data(), spec, FFTW_ESTIMATE);
        inv = fftw_plan_dft_c2r_1d(int(n), spec, line.data(), FFTW_ESTIMATE);
    }
    for (int64_t a = 0; a < n; a++)
        for (int c = 0; c < 3; c++) {
            for (int64_t m = 0; m < n; m++)
                line[size_t(m)] = pa == 0 ? plane[size_t((m * n + a) * 3 + c)] : plane[size_t((a * n + m) * 3 + c)];
            fftw_execute(fwd);
            for (int64_t m = 0; m <= n / 2; m++) {
                const double re = spec[m][0], im = spec[m][1], km = k[size_t(m)];
                spec[m][0] = -im * km;              // (re + i im) * (i k)
                spec[m][1] = re * km;
            }
            spec[0][1] = 0.0;
            if (n % 2 == 0) spec[n / 2][1] = 0.0;
            fftw_execute(inv);
            for (int64_t m = 0; m < n; m++) {
                const size_t at = pa == 0 ? size_t((m * n + a) * 3 + c) : size_t((a * n + m) * 3 + c);
                out[at] = line[size_t(m)] / double(n);
            }
        }
    std::lock_guard<std::mutex> l(plan_lock);
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(spec);
}

// dtfelib.fields._velgrad_terms: each output component as (a, b, coef) terms of g_ab
using Terms = std::vector<std::vector<std::tuple<int, int, double>>>;
Terms velgrad_terms(const std::string& name) {
    Terms t;
    if (name == "gradient") {
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) t.push_back({{a, b, 1.0}});
    } else if (name == "divergence") {
        t.push_back({{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
    } else if (name == "shear") {
        for (int i = 0; i < 2; i++)
            for (int j = i; j < 3; j++) {
                if (i == j) {
                    std::vector<std::tuple<int, int, double>> c;
                    for (int d = 0; d < 3; d++) c.emplace_back(d, d, d == i ? 2.0 / 3.0 : -1.0 / 3.0);
                    t.push_back(c);
                } else {
                    t.push_back({{i, j, 0.5}, {j, i, 0.5}});
                }
            }
    } else if (name == "vorticity") {
        for (int i = 0; i < 3; i++)
            for (int j = i + 1; j < 3; j++) t.push_back({{i, j, 0.5}, {j, i, -0.5}});
    } else if (name == "vweb_tensor") {
        const int pairs[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        for (const auto& p : pairs) {
            if (p[0] == p[1]) t.push_back({{p[0], p[0], 2.0}});
            else t.push_back({{p[0], p[1], 1.0}, {p[1], p[0], 1.0}});
        }
    } else {
        throw std::invalid_argument("no mean-field derivative '" + name + "'");
    }
    return t;
}

double to_real(double v, int bytes) { return bytes == 4 ? double(float(v)) : v; }

void eigen3_desc(double a00, double a01, double a02, double a11, double a12, double a22, double e[3]) {
    const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    const double q = (a00 + a11 + a22) / 3.0;
    const double b00 = a00 - q, b11 = a11 - q, b22 = a22 - q;
    const double p = std::sqrt((b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1) / 6.0);
    if (p < 1.0e-15) {
        e[0] = a00, e[1] = a11, e[2] = a22;
    } else {
        const double inv_p = 1.0 / p;
        const double B00 = b00 * inv_p, B01 = a01 * inv_p, B02 = a02 * inv_p, B11 = b11 * inv_p, B12 = a12 * inv_p,
                     B22 = b22 * inv_p;
        const double det = B00 * (B11 * B22 - B12 * B12) - B01 * (B01 * B22 - B12 * B02) + B02 * (B01 * B12 - B11 * B02);
        const double phi = std::acos(std::min(1.0, std::max(-1.0, det / 2.0))) / 3.0;
        e[0] = q + 2.0 * p * std::cos(phi);
        e[2] = q + 2.0 * p * std::cos(phi + 2.0 * M_PI / 3.0);
        e[1] = 3.0 * q - e[0] - e[2];
    }
    std::sort(e, e + 3, [](double x, double y) { return x > y; });
}

}  // namespace

// ------------------------------------------------------------------------------------------------ cache
int64_t cube_budget() { return budget_now(); }
void cap_cubes(bool on) {
    g_capped = on;
    if (on) drop_cubes();
}
int64_t drop_cubes() {
    std::lock_guard<std::mutex> l(g_lock);
    int64_t freed = 0;
    for (const auto& e : g_cubes) freed += int64_t(e.second->size());
    for (const auto& e : g_smooth) freed += int64_t(e.second->size() * sizeof(float));
    for (const auto& w : g_windows) freed += int64_t(w.v->size());
    for (const auto& e : g_mf) freed += int64_t(e.second->size() * sizeof(double));
    g_cubes.clear();
    g_smooth.clear();
    g_windows.clear();
    g_mf.clear();
    return freed;
}
int64_t drop_smoothed3d(const OutputSet* keep) {
    std::set<std::string> files;
    if (keep)
        for (const auto& f : keep->files)
            if (auto k = cube_key(f.path)) files.insert(k->path);
    std::lock_guard<std::mutex> l(g_lock);
    int64_t freed = 0;
    for (auto it = g_smooth.begin(); it != g_smooth.end();)
        if (!files.count(it->first.file.path)) {
            freed += int64_t(it->second->size() * sizeof(float));
            it = g_smooth.erase(it);
        } else {
            ++it;
        }
    return freed;
}

// ------------------------------------------------------------------------------------------------ planes
std::vector<double> raw_plane(const OutputSet& o, const FieldFile& ff, int axis, int64_t index) {
    const int64_t n = o.n;
    const int bytes = o.bytes;
    const int64_t cells = o.dim == 3 ? n * n * n : n * n;
    const int64_t nbytes = cells * ff.ncomp * bytes;
    if (o.dim == 2) {
        Bytes cube = cached_cube(ff.path, nbytes, std::nullopt);
        const std::vector<char> b = cube ? *cube : read_bytes(ff.path, 0, nbytes);
        std::vector<double> out(static_cast<size_t>(cells * ff.ncomp));
        for (size_t i = 0; i < out.size(); i++) out[i] = value_at(b.data(), int64_t(i), bytes);
        return out;
    }
    if (index < 0 || index >= n)
        throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
    if (Bytes cube = cached_cube(ff.path, nbytes, axis)) return cut(cube->data(), bytes, n, ff.ncomp, axis, index);
    const int64_t row = n * ff.ncomp, layer = n * row;
    if (axis == 0) {
        const auto b = read_bytes(ff.path, index * layer * bytes, layer * bytes);
        std::vector<double> out(static_cast<size_t>(layer));
        for (int64_t i = 0; i < layer; i++) out[size_t(i)] = value_at(b.data(), i, bytes);
        return out;
    }
    std::vector<double> out(static_cast<size_t>(n * n * ff.ncomp));
    std::ifstream in(ff.path, std::ios::binary);
    if (!in) throw std::runtime_error(ff.path + ": cannot be read");
    if (axis == 1) {
        std::vector<char> b(static_cast<size_t>(row * bytes));
        for (int64_t i = 0; i < n; i++) {
            in.seekg((i * layer + index * row) * bytes);
            in.read(b.data(), std::streamsize(b.size()));
            for (int64_t j = 0; j < row; j++) out[size_t(i * row + j)] = value_at(b.data(), j, bytes);
        }
        return out;
    }
    // axis 2: a pass over the file in slabs of whole x-layers, keeping a window of planes centred on this one (the
    // arrow keys go either way; grids._read_plane)
    const auto key = cube_key(ff.path);
    auto from_window = [&](const Window& w) {
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                for (int c = 0; c < ff.ncomp; c++)
                    out[size_t((i * n + j) * ff.ncomp + c)] =
                        value_at(w.v->data(), ((i * n + j) * w.w + (index - w.w0)) * ff.ncomp + c, bytes);
    };
    if (key) {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_windows.begin(); it != g_windows.end(); ++it)
            if (it->key == *key && it->w0 <= index && index < it->w0 + it->w) {
                g_windows.splice(g_windows.end(), g_windows, it);
                from_window(g_windows.back());
                return out;
            }
    }
    const int64_t w = std::max<int64_t>(1, std::min<int64_t>(n, (budget_now() / 16) / (n * row * bytes)));
    const int64_t w0 = std::min(std::max<int64_t>(0, index - w / 2), n - w);
    auto win = std::make_shared<std::vector<char>>(size_t(n * n * w * ff.ncomp * bytes));
    const int64_t step = std::max<int64_t>(1, int64_t(64e6) / (layer * bytes));
    std::vector<char> b;
    const int64_t span = w * ff.ncomp * bytes;     // one (i, j) row's bytes of the window
    for (int64_t i0 = 0; i0 < n; i0 += step) {
        const int64_t k = std::min(step, n - i0);
        b.resize(size_t(k * layer * bytes));
        in.seekg(i0 * layer * bytes);
        in.read(b.data(), std::streamsize(b.size()));
        if (in.gcount() != std::streamsize(b.size())) throw std::runtime_error(ff.path + ": shorter than its grid");
        for (int64_t i = 0; i < k; i++)
            for (int64_t j = 0; j < n; j++)
                std::memcpy(win->data() + ((i0 + i) * n + j) * span, b.data() + (i * layer + j * row + w0 * ff.ncomp) * bytes,
                            size_t(span));
    }
    Window wd{key.value_or(CubeKey{}), w0, w, win};
    from_window(wd);
    if (key) {
        std::lock_guard<std::mutex> l(g_lock);
        g_windows.remove_if([&](const Window& x) { return x.key.path == key->path && !(x.key == *key); });
        g_windows.push_back(std::move(wd));
        while (g_windows.size() > 2) g_windows.pop_front();
    }
    return out;
}

std::vector<double> component_values(const OutputSet& o, const std::string& name, const std::vector<double>& arr_in,
                                     int64_t cells, const std::string& component_in) {
    const int nc = o.ncomp(name);
    std::vector<double> arr = arr_in;
    if (is_curl_field(name)) {          // [W_xy, W_xz, W_yz] = [-w_z, w_y, -w_x] / 2 -> the curl w
        if (nc == 1) {
            for (double& v : arr) v = -2.0 * v;
        } else {
            for (int64_t i = 0; i < cells; i++) {
                double* p = &arr[size_t(i * nc)];
                const double w0 = p[0], w1 = p[1], w2 = p[2];
                p[0] = 2.0 * -w2;
                p[1] = 2.0 * w1;
                p[2] = 2.0 * -w0;
            }
        }
    }
    std::vector<double> out(static_cast<size_t>(cells));
    if (nc > 1) {
        const auto comps = components(name, nc, o.dim);
        const std::string component =
            std::find(comps.begin(), comps.end(), component_in) == comps.end() ? comps[0] : component_in;
        if (component == "norm") {
            for (int64_t i = 0; i < cells; i++) {
                double acc = 0.0;
                for (int c = 0; c < nc; c++) {
                    const double x = arr[size_t(i * nc + c)];
                    acc += x * x;
                }
                out[size_t(i)] = std::sqrt(acc);
            }
        } else if (component.rfind("trace", 0) == 0) {
            const int d = int(std::lround(std::sqrt(double(nc))));
            for (int64_t i = 0; i < cells; i++) {
                double s = 0.0;                 // Python's sum(): 0 + the first, then the rest
                for (int c = 0; c < d; c++) s += arr[size_t(i * nc + c * d + c)];
                out[size_t(i)] = s;
            }
        } else {
            const int shift = comps[0] == "norm" || comps[0].rfind("trace", 0) == 0 ? 1 : 0;
            const int idx = int(std::find(comps.begin(), comps.end(), component) - comps.begin()) - shift;
            for (int64_t i = 0; i < cells; i++) out[size_t(i)] = arr[size_t(i * nc + idx)];
        }
    } else {
        out = arr;
        out.resize(size_t(cells));
    }
    const double f = o.velocity_factor(name);
    for (double& v : out) v *= f;
    return out;
}

bool fold_exact(const OutputSet& o) {
    if (!o.has("streams")) return false;
    const auto s = o.sidecar();
    if (!s) return true;
    const json::value* p = s->if_contains("periodic");
    if (!p) return true;
    if (p->is_bool()) return p->as_bool();
    if (p->is_null()) return false;
    if (p->is_number()) return p->to_number<double>() != 0.0;
    if (p->is_string()) return !p->as_string().empty();
    return true;
}

namespace {
std::vector<double> fold_plane(const OutputSet& o, int axis, int64_t index) {
    auto get = [&](const char* nm) -> std::optional<std::vector<double>> {
        const FieldFile* f = o.file(nm);
        if (!f) return std::nullopt;
        return raw_plane(o, *f, axis, index);
    };
    const auto mask = get("caustic_class"), streams = get("streams"), hidden = get("hidden_streams");
    const size_t cells = size_t(o.dim == 3 ? o.n * o.n : o.n * o.n);
    std::vector<double> out(cells, 0.0);
    const float tol = 1e-3f;                    // dtfelib.io.STREAM_TOL, compared in float32
    for (size_t i = 0; i < cells; i++) {
        bool f = (float((*streams)[i]) - 1.0f) > tol;
        if (hidden) f = f || (int32_t(std::nearbyint(float((*hidden)[i]))) & 1) != 0;
        if (mask) f = f || ((int64_t((*mask)[i]) & 3) == 3);
        out[i] = f ? 1.0 : 0.0;
    }
    return out;
}
}  // namespace

namespace {
std::vector<double> compute_gradient_plane(const OutputSet& o, const FieldFile* vf, int axis, int64_t index) {
    const int64_t n = o.n;
    if (axis < 0 || axis > 2 || index < 0 || index >= n)
        throw std::runtime_error("plane " + std::to_string(index) + " along axis " + std::to_string(axis) +
                                 " is outside an " + std::to_string(n) + "^3 grid");
    const double box = o.length()[0];
    const auto K = derivative_kernel(n, box);
    std::vector<double> w(static_cast<size_t>(n));
    for (int64_t j = 0; j < n; j++) w[size_t(j)] = K[size_t(((index - j) % n + n) % n)];
    const int bytes = o.bytes;
    const int64_t row = n * 3, layer = n * row;
    std::vector<double> plane(static_cast<size_t>(n * n * 3)), normal(static_cast<size_t>(n * n * 3), 0.0);
    // one pass over the grid: the cached cube, else slabs of whole x-layers off the file
    Bytes cube = cached_cube(vf->path, n * layer * bytes, std::nullopt);
    std::ifstream in;
    if (!cube) {
        in.open(vf->path, std::ios::binary);
        if (!in) throw std::runtime_error(vf->path + ": cannot be read");
    }
    const int64_t step = std::max<int64_t>(1, (int64_t(16) << 20) / (n * n * 3 * bytes));
    std::vector<char> buf;
    for (int64_t s = 0; s < n; s += step) {
        const int64_t e = std::min(n, s + step);
        const char* base;
        if (cube) {
            base = cube->data() + s * layer * bytes;
        } else {
            buf.resize(size_t((e - s) * layer * bytes));
            in.seekg(s * layer * bytes);
            in.read(buf.data(), std::streamsize(buf.size()));
            base = buf.data();
        }
        for (int64_t i = s; i < e; i++) {
            const char* L = base + (i - s) * layer * bytes;
            for (int64_t j = 0; j < n; j++)
                for (int64_t l = 0; l < n; l++)
                    for (int c = 0; c < 3; c++) {
                        const double v = value_at(L, j * row + l * 3 + c, bytes);
                        if (axis == 0) {
                            normal[size_t((j * n + l) * 3 + c)] += w[size_t(i)] * v;
                            if (i == index) plane[size_t((j * n + l) * 3 + c)] = v;
                        } else if (axis == 1) {
                            normal[size_t((i * n + l) * 3 + c)] += v * w[size_t(j)];
                            if (j == index) plane[size_t((i * n + l) * 3 + c)] = v;
                        } else {
                            normal[size_t((i * n + j) * 3 + c)] += v * w[size_t(l)];
                            if (l == index) plane[size_t((i * n + j) * 3 + c)] = v;
                        }
                    }
        }
    }
    int rest[2], r = 0;
    for (int a = 0; a < 3; a++)
        if (a != axis) rest[r++] = a;
    std::vector<double> g(static_cast<size_t>(n * n * 9));
    std::vector<double> d(static_cast<size_t>(n * n * 3));
    for (int64_t p = 0; p < n * n; p++)
        for (int a = 0; a < 3; a++) g[size_t(p * 9 + a * 3 + axis)] = normal[size_t(p * 3 + a)];
    for (int pa = 0; pa < 2; pa++) {
        spectral_derivative(plane, n, pa, box, d);
        for (int64_t p = 0; p < n * n; p++)
            for (int a = 0; a < 3; a++) g[size_t(p * 9 + a * 3 + rest[pa])] = d[size_t(p * 3 + a)];
    }
    return g;
}
}  // namespace

std::vector<double> mean_field_gradient_plane(const OutputSet& o, int axis, int64_t index) {
    const FieldFile* vf = o.file("velocity");
    if (!vf) throw std::runtime_error("no velocity grid");
    const auto key = cube_key(vf->path);
    if (!key) throw std::runtime_error(vf->path + " cannot be read");
    const MfKey k{*key, axis, index, o.length()[0]};
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_mf.begin(); it != g_mf.end(); ++it)
            if (it->first == k) {
                g_mf.splice(g_mf.end(), g_mf, it);
                return *g_mf.back().second;
            }
    }
    auto g = std::make_shared<const std::vector<double>>(compute_gradient_plane(o, vf, axis, index));
    const int64_t nb = int64_t(g->size() * sizeof(double)), budget = std::min(kMfPlaneBytes, budget_now() / 4);
    std::lock_guard<std::mutex> l(g_lock);
    g_mf.remove_if([&](const auto& e) { return e.first.key.path == key->path && !(e.first.key == *key); });
    if (nb <= budget) {
        int64_t used = 0;
        for (const auto& e : g_mf) used += int64_t(e.second->size() * sizeof(double));
        while (!g_mf.empty() && used + nb > budget) {
            used -= int64_t(g_mf.front().second->size() * sizeof(double));
            g_mf.pop_front();
        }
        g_mf.emplace_back(k, g);
    }
    return *g;
}

std::vector<double> mean_field_from_gradient(const std::vector<double>& g, int64_t cells, const std::string& name,
                                             int bytes, std::optional<double> scale_factor,
                                             std::optional<double> hubble_h, double lambda_th) {
    auto combine = [&](const std::vector<std::tuple<int, int, double>>& t, int64_t i) {
        double s = 0.0;
        for (const auto& [a, b, coef] : t) s = s + coef * g[size_t(i * 9 + a * 3 + b)];
        return s;
    };
    if (name == "vweb" || name == "vweb_eigenvalues") {
        const auto tensor = velgrad_terms("vweb_tensor");
        const double sqrt_a = scale_factor && *scale_factor > 0 ? std::sqrt(*scale_factor) : 1.0;
        const double h0 = hubble_h && *hubble_h > 0 ? 100.0 * *hubble_h : 1.0;
        const double norm = -sqrt_a / (2.0 * h0);
        const bool eig = name == "vweb_eigenvalues";
        std::vector<double> out(static_cast<size_t>(cells * (eig ? 3 : 1)));
        for (int64_t i = 0; i < cells; i++) {
            double c[6];
            for (int k = 0; k < 6; k++) c[k] = norm * to_real(combine(tensor[size_t(k)], i), bytes);
            double e[3];
            eigen3_desc(c[0], c[1], c[2], c[3], c[4], c[5], e);
            if (eig) {
                for (int k = 0; k < 3; k++) out[size_t(i * 3 + k)] = to_real(e[k], bytes);
            } else {
                int count = 0;
                for (int k = 0; k < 3; k++)
                    count += bytes == 4 ? int(float(e[k]) > float(lambda_th)) : int(e[k] > lambda_th);
                out[size_t(i)] = double(count);
            }
        }
        return out;
    }
    const auto terms = velgrad_terms(name);
    const int nc = int(terms.size());
    std::vector<double> out(static_cast<size_t>(cells * nc));
    for (int64_t i = 0; i < cells; i++)
        for (int c = 0; c < nc; c++) out[size_t(i * nc + c)] = to_real(combine(terms[size_t(c)], i), bytes);
    return out;
}

namespace {
// the plane a map takes its values from: as stored (components last), or the mean field from the velocity
std::vector<double> slice_source(const OutputSet& o, const std::string& name, int axis, int64_t index,
                                 const std::string& gradient) {
    const bool mean = o.from_velocity(name, gradient);
    if (mean) {
        const FieldFile* vel = o.file("velocity");
        if (vel && o.dim == 3 && o.box) {
            const auto written = mean_field_files(vel->path, o.length()[0]);
            if (auto it = written.find(name); it != written.end()) {
                const int nc = ncomp_of(name, 3);
                struct stat st {};
                if (::stat(it->second.c_str(), &st) == 0 && int64_t(st.st_size) == o.n * o.n * o.n * nc * o.bytes)
                    return raw_plane(o, FieldFile{name, it->second, nc, vel->averaged}, axis, index);
            }
        }
        const bool web = name == "vweb" || name == "vweb_eigenvalues";
        const auto a = o.redshift ? std::optional<double>(1.0 / (1.0 + *o.redshift)) : std::nullopt;
        return mean_field_from_gradient(mean_field_gradient_plane(o, axis, index), o.n * o.n, name, o.bytes, a,
                                        web ? o.header_hubble() : std::nullopt,
                                        web ? run_lambda_th(o.root + ".runlog") : 0.3);
    }
    const FieldFile* f = o.file(name);
    if (!f) throw std::runtime_error("no " + name + " grid");
    return raw_plane(o, *f, axis, index);
}
}  // namespace

Plane slice(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
            const std::string& component, const std::string& gradient) {
    const int64_t index = index_in ? *index_in : o.n / 2;
    const int64_t n = o.n;
    Plane p = make_plane(n, n);
    if (name == "caustic" && fold_exact(o)) {
        p.v = fold_plane(o, axis, index);
        return p;
    }
    p.v = component_values(o, name, slice_source(o, name, axis, index, gradient), n * n, component);
    return p;
}

Plane map_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& component,
                const std::string& gradient, double smooth_sigma, bool smooth3d, std::optional<bool> wrap) {
    if (smooth3d && smooth_sigma > 0 && smooth3d_kind(o, name, gradient).empty()) {
        if (!smoothed3d_kept(o, name, component, smooth_sigma)) {
            const std::string why = smooth3d_why(o, name, gradient);
            if (!why.empty())
                throw Smooth3DRefused("Not smoothed in 3D: " + why + ". Untick 3D beside Smoothing to see the map.");
        }
        const auto cube = smoothed3d_cube(o, name, component, smooth_sigma);
        const int64_t n = o.n;
        if (axis < 0 || axis > 2 || index < 0 || index >= n)
            throw std::runtime_error("plane " + std::to_string(index) + " outside 0.." + std::to_string(n - 1));
        Plane p = make_plane(n, n);
        size_t at = 0;
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++) {
                const int64_t c = axis == 0 ? (index * n + a) * n + b : axis == 1 ? (a * n + index) * n + b
                                                                                    : (a * n + b) * n + index;
                p.v[at++] = double((*cube)[size_t(c)]);
            }
        return p;
    }
    Plane p = slice(o, name, axis, index, component, gradient);
    smooth(p, smooth_sigma, wrap.value_or(o.wraps()));
    return p;
}

std::string average_why_not(const std::string& name, const std::string& component) {
    if (name == "tweb" || name == "vweb" || component == "class") return "a class map shows one plane";
    if (name == "caustic" || name == "caustic_class" || name == "hidden_streams")
        return "a map of flags shows one plane";
    return "";
}

namespace {
// planes i0 .. i0+k-1 (mod n) and f x f blocks, by volume
Plane volume_average(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient) {
    const int64_t n = o.n, m = n / f;
    Plane out = make_plane(m, m);
    for (int64_t t = 0; t < k; t++) {
        const Plane p = slice(o, name, axis, ((i0 + t) % n + n) % n, component, gradient);
        for (int64_t r = 0; r < n; r++)
            for (int64_t c = 0; c < n; c++) out.v[size_t((r / f) * m + c / f)] += p.v[size_t(r * n + c)];
    }
    const double cells = double(k * f * f);
    for (double& v : out.v) v /= cells;
    return out;
}
}  // namespace

Plane averaged_plane(const OutputSet& o, const std::string& name, int axis, int64_t i0, int64_t k, int64_t f,
                     const std::string& component, const std::string& gradient, std::optional<bool> wrap_in) {
    const int64_t n = o.n;
    if (o.dim == 2) k = 1, axis = 2, i0 = 0;
    k = std::max<int64_t>(1, std::min(k, n));
    f = std::max<int64_t>(1, f);
    if (n % f) throw std::runtime_error("a block of " + std::to_string(f) + " cells does not divide " + std::to_string(n));
    if (k > 1 || f > 1) {
        const std::string why = average_why_not(name, component);
        if (!why.empty()) throw std::runtime_error("not averaged: " + why);
    }
    if (!wrap_in.value_or(o.wraps())) i0 = std::min(std::max<int64_t>(0, i0), n - k);
    const bool mass = name == "velocity" && o.has("density") &&
                      (component == "norm" || component == "x" || component == "y" || component == "z");
    if (!mass) return volume_average(o, name, axis, i0, k, f, component, gradient);
    const int64_t m = n / f;
    const int comps = o.dim == 2 ? 2 : 3;
    std::vector<double> W(size_t(m * m), 0.0), M[3];
    for (auto& v : M) v.assign(size_t(m * m), 0.0);
    for (int64_t t = 0; t < k; t++) {
        const int64_t i = ((i0 + t) % n + n) % n;
        const Plane rho = slice(o, "density", axis, i, "value");
        for (int q = 0; q < comps; q++) {
            const Plane vq = slice(o, "velocity", axis, i, std::string(1, "xyz"[q]));
            for (int64_t r = 0; r < n; r++)
                for (int64_t c = 0; c < n; c++) {
                    const double w0 = rho.v[size_t(r * n + c)];
                    const double w = std::isfinite(w0) && w0 > 0 ? w0 : 0.0;     // no negative mass
                    const size_t b = size_t((r / f) * m + c / f);
                    M[q][b] += w * vq.v[size_t(r * n + c)];
                    if (q == 0) W[b] += w;
                }
        }
    }
    std::vector<double> plain[3];               // a block without mass: its plain mean
    if (std::any_of(W.begin(), W.end(), [](double w) { return !(w > 0); }))
        for (int q = 0; q < comps; q++)
            plain[q] = volume_average(o, "velocity", axis, i0, k, f, std::string(1, "xyz"[q]), gradient).v;
    Plane out = make_plane(m, m);
    for (size_t b = 0; b < out.v.size(); b++) {
        double v[3] = {0, 0, 0};
        for (int q = 0; q < comps; q++) v[q] = W[b] > 0 ? M[q][b] / W[b] : plain[q][b];
        out.v[b] = component == "norm" ? std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) : v[component[0] - 'x'];
    }
    return out;
}

Plane slab_plane(const OutputSet& o, const std::string& name, int axis, int64_t index, int64_t thickness,
                 const std::string& component, const std::string& gradient, std::optional<bool> wrap) {
    if (thickness <= 1 || o.dim == 2) return slice(o, name, axis, index, component, gradient);
    return averaged_plane(o, name, axis, index - (thickness - 1) / 2, thickness, 1, component, gradient, wrap);
}

Plane matched_plane(const OutputSet& fine, int64_t coarse_n, const std::string& name, int axis, int64_t index,
                    const std::string& component, const std::string& gradient) {
    if (coarse_n <= 0 || fine.n % coarse_n)
        throw std::runtime_error(std::to_string(coarse_n) + " cells do not divide the " + std::to_string(fine.n) +
                                 "-cell grid");
    const int64_t f = fine.n / coarse_n;
    if (f == 1) return slice(fine, name, axis, index, component, gradient);
    return averaged_plane(fine, name, axis, index * f, fine.dim == 2 ? 1 : f, f, component, gradient, false);
}

bool comparable_across(const OutputSet& a, const OutputSet& b, const std::string& name) {
    if (a.root == b.root || a.dim != b.dim || !a.n || !b.n) return false;
    if (std::max(a.n, b.n) % std::min(a.n, b.n)) return false;
    if (a.field_key(name) != b.field_key(name)) return false;
    if (a.box.has_value() != b.box.has_value()) return false;
    const auto la = a.lo(), lb = b.lo(), na = a.length(), nb = b.length();
    for (size_t i = 0; i < la.size(); i++)
        if (std::fabs(la[i] - lb[i]) > 1e-8 + 1e-5 * std::fabs(lb[i]) || std::fabs(na[i] - nb[i]) > 1e-8 + 1e-5 * std::fabs(nb[i]))
            return false;
    const auto fa = a.field_names(), fb = b.field_names();
    if (std::find(fa.begin(), fa.end(), name) == fa.end() || std::find(fb.begin(), fb.end(), name) == fb.end())
        return false;
    return a.ncomp(name) == b.ncomp(name);
}

std::vector<int64_t> range_planes(int64_t n, int planes) {
    std::vector<int64_t> out;
    const int64_t k = std::max<int64_t>(1, std::min<int64_t>(n, planes));
    for (int64_t j = 0; j < k; j++) {
        const int64_t i = std::min(n - 1, int64_t((double(j) + 0.5) * double(n) / double(k)));
        if (out.empty() || out.back() != i) out.push_back(i);
    }
    return out;
}

std::pair<double, double> cube_range(const OutputSet& o, const std::string& name, const std::string& component,
                                     const std::string& gradient, bool log, double clip_lo, double clip_hi,
                                     bool symmetric, bool nodata, int planes) {
    std::vector<double> all;
    if (o.dim == 2) {
        all = slice(o, name, 2, 0, component, gradient).v;
    } else {
        for (int64_t i : range_planes(o.n, planes)) {
            const Plane p = slice(o, name, 0, i, component, gradient);
            all.insert(all.end(), p.v.begin(), p.v.end());
        }
    }
    return value_range(all, log, clip_lo, clip_hi, symmetric, nodata);
}

std::vector<std::string> source_files(const OutputSet& o, const std::string& name, const std::string& gradient) {
    std::vector<std::string> names;
    if (name == "caustic" && fold_exact(o)) {
        names = {"caustic_class", "streams", "hidden_streams"};
    } else if (o.from_velocity(name, gradient)) {
        const FieldFile* vel = o.file("velocity");
        if (vel && o.dim == 3 && o.box) {
            const auto written = mean_field_files(vel->path, o.length()[0]);
            if (auto it = written.find(name); it != written.end()) {
                struct stat st {};
                if (::stat(it->second.c_str(), &st) == 0 &&
                    int64_t(st.st_size) == o.n * o.n * o.n * ncomp_of(name, 3) * o.bytes)
                    return {it->second};
            }
        }
        names = {"velocity"};
    } else {
        names = {name};
    }
    std::vector<std::string> out;
    for (const auto& nm : names)
        if (const FieldFile* f = o.file(nm)) out.push_back(f->path);
    return out;
}

std::optional<Arrows> arrow_field(const OutputSet& o, const std::string& name, int axis, std::optional<int64_t> index_in,
                                  int per_side, double smooth_sigma, const std::string& gradient,
                                  const ArrowOptions& opt) {
    const FieldFile* ff = o.file(name);
    if (!ff || ff->ncomp != o.dim) return std::nullopt;
    int rest[2] = {0, 1};
    if (o.dim == 3) {
        int r = 0;
        for (int a = 0; a < 3; a++)
            if (a != axis) rest[r++] = a;
    }
    const int64_t index = index_in ? *index_in : o.n / 2;
    const auto src = slice_source(o, name, axis, index, gradient);
    const int64_t n = o.n;
    const bool wrap = opt.wrap.value_or(o.wraps());
    Plane u = make_plane(n, n), v = make_plane(n, n);
    u.v = component_values(o, name, src, n * n, std::string(1, "xyz"[rest[0]]));
    v.v = component_values(o, name, src, n * n, std::string(1, "xyz"[rest[1]]));
    // the weights: the density (the velocity's mass), smoothed with the momentum so the ratio stays a velocity
    std::optional<Plane> rho;
    std::vector<double> ru, rv;     // the velocity itself, for a block without mass
    if (opt.mass && name == "velocity" && o.has("density")) {
        rho = slice(o, "density", axis, index);
        ru = u.v, rv = v.v;
        for (size_t k = 0; k < rho->v.size(); k++) {
            const double w = std::isfinite(rho->v[k]) ? std::max(rho->v[k], 0.0) : 0.0;
            rho->v[k] = w;
            u.v[k] *= w;
            v.v[k] *= w;
        }
    }
    if (smooth_sigma > 0) {
        smooth(u, smooth_sigma, wrap);
        smooth(v, smooth_sigma, wrap);
        if (rho) smooth(*rho, smooth_sigma, wrap);
    }
    const int64_t n0 = n, n1 = n;
    const int64_t step = std::max<int64_t>(1, int64_t(std::nearbyint(double(std::max(n0, n1)) / per_side)));
    const int64_t m0 = n0 / step * step, m1 = n1 / step * step;
    if (m0 == 0 || m1 == 0) return std::nullopt;
    Arrows a;
    a.rows = m0 / step;
    a.cols = m1 / step;
    a.weighting = rho ? "mass" : "volume";
    a.u.assign(size_t(a.rows * a.cols), 0.0);
    a.v.assign(size_t(a.rows * a.cols), 0.0);
    const double inv = 1.0 / double(step * step);
    for (int64_t i = 0; i < a.rows; i++)
        for (int64_t j = 0; j < a.cols; j++) {
            double su = 0, sv = 0, sm = 0;
            for (int64_t p = 0; p < step; p++)
                for (int64_t q = 0; q < step; q++) {
                    const size_t c = size_t((i * step + p) * n1 + j * step + q);
                    su += u.v[c];
                    sv += v.v[c];
                    if (rho) sm += rho->v[c];
                }
            double bu = su * inv, bv = sv * inv;
            if (rho) {
                if (sm > 0) {
                    bu = su / sm, bv = sv / sm;
                } else {        // no mass in the block: the plain mean of the velocity
                    bu = bv = 0;
                    for (int64_t p = 0; p < step; p++)
                        for (int64_t q = 0; q < step; q++) {
                            const size_t c = size_t((i * step + p) * n1 + j * step + q);
                            bu += ru[c] * inv;
                            bv += rv[c] * inv;
                        }
                }
            }
            a.u[size_t(i * a.cols + j)] = bu;
            a.v[size_t(i * a.cols + j)] = bv;
        }
    for (int64_t i = 0; i < a.rows; i++) a.c0.push_back((double(i) + 0.5) * double(step));
    for (int64_t j = 0; j < a.cols; j++) a.c1.push_back((double(j) + 0.5) * double(step));
    double vmax = 0.0;
    std::vector<double> speeds;
    for (size_t k = 0; k < a.u.size(); k++) {
        const double sp = std::sqrt(a.u[k] * a.u[k] + a.v[k] * a.v[k]);
        if (std::isfinite(sp)) speeds.push_back(sp);
        vmax = std::max(vmax, sp);
    }
    double ref = vmax;
    if (opt.p95 && !speeds.empty()) ref = np_percentiles(speeds, {kArrowPercentile})[0];
    const double scale = ref > 0 ? 1.0 / ref : 0.0;
    for (int64_t i = 0; i < a.rows; i++)
        for (int64_t j = 0; j < a.cols; j++) {
            double du = a.u[size_t(i * a.cols + j)] * scale, dv = -a.v[size_t(i * a.cols + j)] * scale;
            if (opt.p95) {
                const double len = std::hypot(du, dv);
                if (len > kArrowCap) {
                    du *= kArrowCap / len;
                    dv *= kArrowCap / len;
                    a.capped++;
                }
            }
            a.x.push_back(a.c0[size_t(i)]);
            a.y.push_back(double(n1) - a.c1[size_t(j)]);
            a.dx.push_back(du);
            a.dy.push_back(dv);
        }
    a.spacing = double(step);
    a.vmax = vmax;
    a.ref = ref;
    if (ref > 0 && std::isfinite(ref)) {
        const double mag = std::pow(10.0, std::floor(std::log10(ref)));
        double key = mag;
        for (double m : {2.0, 5.0, 10.0})
            if (m * mag <= ref * (1 + 1e-12)) key = m * mag;
        a.key_speed = key;
        a.key_length = key / ref;
    }
    a.axes[0] = rest[0];
    a.axes[1] = rest[1];
    return a;
}


// ------------------------------------------------------------------------------------------------ coarse copies
namespace {
struct CoarseMemo {
    std::string stamp;                              // the stamp file's mtime and size, and the files vouched for
    std::shared_ptr<const OutputSet> out;
};
std::mutex g_coarse_lock;
std::map<std::pair<std::string, int>, CoarseMemo> g_coarse;     // (output root, level)

std::vector<std::string> preview_names(const OutputSet& o, const std::string& name) {
    std::vector<std::string> out;
    if (name == "caustic" && fold_exact(o)) {
        for (const char* nm : {"caustic_class", "streams", "hidden_streams"})
            if (o.has(nm)) out.emplace_back(nm);
    } else if (o.has(name)) {
        out.push_back(name);
    }
    return out;
}
int64_t file_bytes(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    int64_t cells = 1;
    for (int d = 0; d < o.dim; d++) cells *= o.n;
    return f ? cells * f->ncomp * o.bytes : 0;
}
}  // namespace

std::shared_ptr<const OutputSet> coarse_output(const std::shared_ptr<const OutputSet>& o, int level) {
    if (!o || o->dim != 3 || o->parent || !o->n || level >= o->n) return nullptr;
    struct stat st {};
    if (::stat(coarse_stamp_path(o->root, level).c_str(), &st) != 0) return nullptr;
    const auto vouched = coarse_files(o->root, level);
    std::string stamp = std::to_string(int64_t(st.st_size));
#ifdef __APPLE__
    stamp += ":" + std::to_string(int64_t(st.st_mtimespec.tv_sec)) + "." + std::to_string(st.st_mtimespec.tv_nsec);
#else
    stamp += ":" + std::to_string(int64_t(st.st_mtim.tv_sec)) + "." + std::to_string(st.st_mtim.tv_nsec);
#endif
    for (const auto& [k, v] : vouched) stamp += "|" + k + "=" + v;
    const auto mk = std::make_pair(o->root, level);
    {
        std::lock_guard<std::mutex> l(g_coarse_lock);
        auto it = g_coarse.find(mk);
        if (it != g_coarse.end() && it->second.stamp == stamp) return it->second.out;
    }
    std::shared_ptr<const OutputSet> made;
    if (!vouched.empty()) {
        const std::string root = (fs::path(vouched.begin()->second).parent_path() / o->prefix).string();
        auto c = std::make_shared<OutputSet>(root, o->box, o->redshift, o->title, 3, o->sim, o->snap);
        std::set<std::string> keep;
        for (const auto& [k, v] : vouched) keep.insert(fs::path(v).lexically_normal().string());
        std::vector<FieldFile> files;
        if (c->n == level)
            for (const auto& f : c->files)
                if (keep.count(fs::path(f.path).lexically_normal().string())) files.push_back(f);
        c->files = files;
        c->parent = o;
        c->level = level;
        if (*c) made = c;
    }
    std::lock_guard<std::mutex> l(g_coarse_lock);
    g_coarse[mk] = CoarseMemo{stamp, made};
    return made;
}

std::shared_ptr<const OutputSet> preview_output(const std::shared_ptr<const OutputSet>& o, const std::string& name,
                                                const std::string& gradient, const std::vector<int>& levels_in) {
    if (!o || o->dim != 3 || o->from_velocity(name, gradient)) return nullptr;
    const auto names = preview_names(*o, name);
    if (names.empty()) return nullptr;
    std::vector<int> levels = levels_in;
    std::sort(levels.rbegin(), levels.rend());
    for (int level : levels) {
        const auto c = coarse_output(o, level);
        if (!c || std::any_of(names.begin(), names.end(), [&](const std::string& nm) { return !c->has(nm); })) continue;
        int64_t total = 0;
        for (const auto& nm : names) total += file_bytes(*c, nm);
        if (total <= kPreviewBytes) return c;
    }
    return nullptr;
}

bool plane_ready(const OutputSet& o, const std::string& name, int axis, int64_t index, const std::string& gradient,
                 int64_t min_bytes) {
    if (o.dim != 3 || axis != 2) return true;
    if (o.from_velocity(name, gradient)) return true;
    int64_t total = 0;
    for (const auto& nm : preview_names(o, name)) {
        const FieldFile* f = o.file(nm);
        const auto key = cube_key(f->path);
        bool quick = false;
        if (key) {
            std::lock_guard<std::mutex> l(g_lock);
            quick = std::any_of(g_cubes.begin(), g_cubes.end(), [&](const auto& e) { return e.first == *key; }) ||
                    std::any_of(g_windows.begin(), g_windows.end(), [&](const Window& w) {
                        return w.key == *key && w.w0 <= index && index < w.w0 + w.w;
                    });
        }
        if (!quick) total += file_bytes(o, nm);
    }
    return total < min_bytes;
}

// ------------------------------------------------------------------------------------------------ 3D smoothing
void gauss3d(std::vector<float>& cube, int64_t n0, int64_t n1, int64_t n2, double sigma, bool wrap) {
    if (!(sigma > 0)) return;
    const int64_t dims[3] = {n0, n1, n2};
    static std::mutex plan_lock;
    for (int axis = 0; axis < 3; axis++) {
        // a line of m values; mirrored (an open box) it is transformed as m values and their mirror image: 2m
        const int64_t m = dims[axis], M = wrap ? m : 2 * m, h = M / 2 + 1;
        std::vector<float> g(static_cast<size_t>(h));
        for (int64_t k = 0; k < h; k++) {
            const double x = sigma * 2.0 * M_PI * (double(k) * (1.0 / double(M)));   // numpy rfftfreq: k * (1/M)
            g[size_t(k)] = float(std::exp(-0.5 * (x * x)));
        }
        // the lines along 'axis': start offsets and the stride between their values
        const int64_t stride = axis == 0 ? n1 * n2 : axis == 1 ? n2 : 1;
        const int64_t lines = (n0 * n1 * n2) / m;
        auto line_start = [&](int64_t L) -> int64_t {
            if (axis == 0) return L;                                   // L over (j, k)
            if (axis == 1) return (L / n2) * n1 * n2 + (L % n2);       // L over (i, k)
            return L * n2;                                             // L over (i, j)
        };
        fftwf_plan fwd, inv;
        float* probe = fftwf_alloc_real(size_t(M));
        fftwf_complex* pspec = fftwf_alloc_complex(size_t(h));
        {
            std::lock_guard<std::mutex> l(plan_lock);
            fwd = fftwf_plan_dft_r2c_1d(int(M), probe, pspec, FFTW_ESTIMATE);
            inv = fftwf_plan_dft_c2r_1d(int(M), pspec, probe, FFTW_ESTIMATE);
        }
        const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const int64_t per = (lines + nt - 1) / nt;
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < nt; t++) {
            const int64_t L0 = int64_t(t) * per, L1 = std::min(lines, L0 + per);
            if (L0 >= L1) break;
            pool.emplace_back([&, L0, L1] {
                float* line = fftwf_alloc_real(size_t(M));
                fftwf_complex* spec = fftwf_alloc_complex(size_t(h));
                const float inv_m = 1.0f / float(M);
                for (int64_t L = L0; L < L1; L++) {
                    float* base = cube.data() + line_start(L);
                    for (int64_t q = 0; q < m; q++) line[q] = base[q * stride];
                    if (!wrap)
                        for (int64_t q = 0; q < m; q++) line[M - 1 - q] = line[q];
                    fftwf_execute_dft_r2c(fwd, line, spec);
                    for (int64_t k = 0; k < h; k++) {
                        spec[k][0] *= g[size_t(k)];
                        spec[k][1] *= g[size_t(k)];
                    }
                    spec[0][1] = 0.0f;                     // irfft drops the imaginary parts of DC and Nyquist
                    if (M % 2 == 0) spec[h - 1][1] = 0.0f;
                    fftwf_execute_dft_c2r(inv, spec, line);
                    for (int64_t q = 0; q < m; q++) base[q * stride] = line[q] * inv_m;
                }
                fftwf_free(line);
                fftwf_free(spec);
            });
        }
        for (auto& th : pool) th.join();
        std::lock_guard<std::mutex> l(plan_lock);
        fftwf_destroy_plan(fwd);
        fftwf_destroy_plan(inv);
        fftwf_free(probe);
        fftwf_free(pspec);
    }
}

std::string smooth3d_kind(const OutputSet& o, const std::string& name, const std::string& gradient, bool hires) {
    const auto derived = o.derived_fields();
    const bool is_derived =
        std::any_of(derived.begin(), derived.end(), [&](const auto& p) { return p.first == name; });
    if (!o.has(name) && !is_derived) return "no map shown";
    if (o.dim != 3) return "a 2D grid is its one plane";
    if (hires) return "a hi-res slice is a plane of points, not a slice of the grid";
    if (name == "caustic" && fold_exact(o)) return "the fold map is computed slice by slice";
    if (name == "tweb" || name == "vweb") return "a class map is not smoothed";
    if (is_derived || (gradient == "mean-field" && o.gradient_family(name, gradient) == "mean" &&
                       o.estimator_label() == "PS-DTFE" && !o.face_gradient())) {
        bool written = false;
        if (const FieldFile* vel = o.file("velocity"); vel && o.box && !o.parent) {
            const auto files = mean_field_files(vel->path, o.length()[0]);
            if (auto it = files.find(name); it != files.end()) {
                struct stat st {};
                written = ::stat(it->second.c_str(), &st) == 0 &&
                          int64_t(st.st_size) == o.n * o.n * o.n * ncomp_of(name, 3) * o.bytes;
            }
        }
        return written ? "the mean field from the velocity is smoothed in 2D only"
                       : "this map is computed slice by slice from the velocity (the mean field)";
    }
    return "";
}

double smooth3d_need(const OutputSet& o, const std::string& name) {
    const FieldFile* f = o.file(name);
    if (!f) return 0.0;
    const double cells = double(o.n) * double(o.n) * double(o.n);
    const double raw = cube_kept(f->path) ? 0.0 : cells * f->ncomp * o.bytes;
    const double values = (f->ncomp > 1 || is_curl_field(name) || o.bytes > 4) ? 8.0 * cells : 0.0;
    return raw + values + 4.0 * cells + 2 * kSmooth3dChunk;
}

std::string smooth3d_why(const OutputSet& o, const std::string& name, const std::string& gradient, bool hires) {
    const std::string why = smooth3d_kind(o, name, gradient, hires);
    if (!why.empty()) return why;
    if (4.0 * double(o.n) * double(o.n) * double(o.n) > double(budget_now()))
        return g_capped ? "while a job runs Explore keeps no cube this large, so every layer would be smoothed again"
                        : "the smoothed cube is larger than the memory Explore keeps for grids, so every layer would be "
                          "smoothed again";
    const double need = smooth3d_need(o, name);
    if (need > 0) {
        const double free_b = available_memory_bytes();
        if (free_b > 0 && need / 1e9 > free_b / 1e9 - kSmooth3dHeadroomGB) {
            char b[256];
            std::snprintf(b, sizeof b,
                          "smoothing this %lld\u00b3 cube needs about %.1f GB and %.0f GB is free (it keeps %.0f GB "
                          "for the other programs)",
                          (long long)o.n, need / 1e9, free_b / 1e9, kSmooth3dHeadroomGB);
            return b;
        }
    }
    return "";
}

namespace {
std::optional<SmoothKey> smooth_key(const OutputSet& o, const std::string& name, const std::string& component,
                                    double sigma) {
    const FieldFile* f = o.file(name);
    if (!f) return std::nullopt;
    const auto k = cube_key(f->path);
    if (!k) return std::nullopt;
    return SmoothKey{*k, name, component, py_round(sigma, 6), py_round(o.velocity_factor(name), 12)};
}
}  // namespace

bool smoothed3d_kept(const OutputSet& o, const std::string& name, const std::string& component, double sigma) {
    const auto key = smooth_key(o, name, component, sigma);
    if (!key) return false;
    std::lock_guard<std::mutex> l(g_lock);
    return std::any_of(g_smooth.begin(), g_smooth.end(), [&](const auto& e) { return e.first == *key; });
}

std::shared_ptr<const std::vector<float>> smoothed3d_cube(const OutputSet& o, const std::string& name,
                                                          const std::string& component, double sigma) {
    const FieldFile* f = o.file(name);
    const auto key = smooth_key(o, name, component, sigma);
    if (!f || !key) throw std::runtime_error((f ? f->path : name) + " cannot be read");
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (auto it = g_smooth.begin(); it != g_smooth.end(); ++it)
            if (it->first == *key) {
                g_smooth.splice(g_smooth.end(), g_smooth, it);
                return g_smooth.back().second;
            }
    }
    const int64_t n = o.n, cells = n * n * n, nbytes = cells * f->ncomp * o.bytes;
    Bytes raw = cached_cube(f->path, nbytes, std::nullopt);
    if (!raw) raw = std::make_shared<const std::vector<char>>(read_bytes(f->path, 0, nbytes));
    auto cube = std::make_shared<std::vector<float>>(static_cast<size_t>(cells));
    if (f->ncomp == 1 && !is_curl_field(name)) {
        for (int64_t i = 0; i < cells; i++) (*cube)[size_t(i)] = float(value_at(raw->data(), i, o.bytes));
        gauss3d(*cube, n, n, n, sigma, o.wraps());
        const double factor = o.velocity_factor(name);
        if (factor != 1.0)
            for (float& v : *cube) v *= float(factor);
    } else {                                // a vector's or tensor's component: the map's values first, in chunks
        const int64_t chunk = std::max<int64_t>(1, int64_t(4) << 20);
        std::vector<double> part;
        for (int64_t s = 0; s < cells; s += chunk) {
            const int64_t k = std::min(chunk, cells - s);
            part.resize(size_t(k * f->ncomp));
            for (int64_t i = 0; i < k * f->ncomp; i++) part[size_t(i)] = value_at(raw->data(), s * f->ncomp + i, o.bytes);
            const auto vals = component_values(o, name, part, k, component);
            for (int64_t i = 0; i < k; i++) (*cube)[size_t(s + i)] = float(vals[size_t(i)]);
        }
        raw.reset();
        gauss3d(*cube, n, n, n, sigma, o.wraps());
    }
    std::shared_ptr<const std::vector<float>> out = cube;
    const int64_t bytes = cells * int64_t(sizeof(float));
    std::lock_guard<std::mutex> l(g_lock);
    g_smooth.remove_if([&](const auto& e) { return e.first.file.path == key->file.path && !(e.first.file == key->file); });
    if (bytes <= budget_now()) {
        make_room_locked(bytes);
        g_smooth.emplace_back(*key, out);
    }
    return out;
}

}  // namespace lamina::explore
