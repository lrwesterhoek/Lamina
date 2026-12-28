#include "explore_hires.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>

#include "explore_slice.h"
#include "free_later.h"
#include "side_by_side.h"
#include "util.h"
#include "../posix_compat.h"
#include "../gb_units.h"

namespace fs = std::filesystem;

namespace lamina::explore {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
const char* const kAxes = "xyz";

int axis_index(const std::string& a) { return a == "x" ? 0 : a == "y" ? 1 : 2; }

std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

double num_at(const json::object& o, const char* key, double dflt = 0) {
    const auto* v = o.if_contains(key);
    return v && (v->is_number()) ? json_num(*v) : dflt;
}
int64_t int_at(const json::object& o, const char* key, int64_t dflt) {
    const auto* v = o.if_contains(key);
    return v && v->is_number() ? json_int(*v) : dflt;
}
std::string str_at(const json::object& o, const char* key, const std::string& dflt = "") {
    const auto* v = o.if_contains(key);
    return v && v->is_string() ? json_str(*v) : dflt;
}

// ---- block averaging for the screen: a mean of each f x f block (NaN-aware), a mask's maximum
struct Arr {                              // a plane in rows x cols (row-major)
    std::vector<double> v;
    int64_t rows = 0, cols = 0;
};

// (in squares of 64 cells: a plane of 4096^2 read down its columns one at a time cost a cache miss per value)
Arr transposed(const Arr& a) {
    Arr t;
    t.rows = a.cols, t.cols = a.rows;
    t.v.resize(a.v.size());
    constexpr int64_t B = 64;
#pragma omp parallel for schedule(static) if (a.v.size() > (1u << 18))
    for (int64_t r0 = 0; r0 < a.rows; r0 += B)
        for (int64_t c0 = 0; c0 < a.cols; c0 += B)
            for (int64_t r = r0; r < std::min(a.rows, r0 + B); r++)
                for (int64_t c = c0; c < std::min(a.cols, c0 + B); c++) t.v[size_t(c * a.rows + r)] = a.v[size_t(r * a.cols + c)];
    return t;
}

// explore_stack._blocked / explore.pts_plane's block mean: 'python' drops the partial edge blocks, else they are
// averaged over the cells they hold (choice 44). 'f32': each mean rounded to float32 (a stack's), 'mask': the maximum.
// 'nan_aware' (a stack): NaN cells are left out of a block (all NaN: NaN).
Arr blocked(Arr a, int64_t max_side, bool mask, bool f32, bool nan_aware, bool python, int& factor) {
    const int64_t f = std::max<int64_t>(1, int64_t(std::ceil(double(std::max(a.rows, a.cols)) /
                                                             double(std::max<int64_t>(1, max_side)))));
    factor = int(f);
    if (f == 1) return a;                     // (as it is: moved, not copied)
    Arr o;
    o.rows = python ? a.rows / f : (a.rows + f - 1) / f;
    o.cols = python ? a.cols / f : (a.cols + f - 1) / f;
    o.v.assign(size_t(o.rows * o.cols), 0.0);
    bool any_nan = false;
    if (nan_aware && !mask) {
        const int64_t n = int64_t(a.v.size());
        const double* av = a.v.data();
#pragma omp parallel for schedule(static) reduction(|| : any_nan) if (n > (1 << 18))
        for (int64_t i = 0; i < n; i++)
            if (std::isnan(av[i])) any_nan = true;
    }
#pragma omp parallel for schedule(static) if (o.rows * o.cols * f * f > (1 << 18))
    for (int64_t R = 0; R < o.rows; R++)
        for (int64_t C = 0; C < o.cols; C++) {
            const int64_t r1 = std::min(a.rows, (R + 1) * f), c1 = std::min(a.cols, (C + 1) * f);
            double s = 0, mx = -std::numeric_limits<double>::infinity();
            int64_t n = 0;
            for (int64_t r = R * f; r < r1; r++)
                for (int64_t c = C * f; c < c1; c++) {
                    const double x = a.v[size_t(r * a.cols + c)];
                    if (mask) {
                        if (!std::isnan(x)) mx = std::max(mx, x), n++;
                    } else if (any_nan) {
                        if (!std::isnan(x)) s += x, n++;
                    } else {
                        s += x, n++;
                    }
                }
            double v = mask ? (n ? mx : kNaN) : (n ? s / double(n) : kNaN);
            if (f32 && !std::isnan(v)) v = double(float(v));
            o.v[size_t(R * o.cols + C)] = v;
        }
    return o;
}

// ---- point-evaluated planes (dtfelib.io.PointPlane)
struct PtsSpec {
    const char* field;                    // Explore's
    const char* ext;
    int comps;
    double exp;                           // the velocity unit's scale exponent (-1: none)
    bool ints;
};
const PtsSpec kPts[] = {
    {"density", ".pts_den", 1, -1, false},     {"streams", ".pts_streams", 1, -1, true},
    {"velocity", ".pts_vel", 3, 0.5, false},   {"dispersion", ".pts_velDisp", 6, 1.0, false},
    {"divergence", ".pts_velGrad", 9, 0.5, false}, {"shear", ".pts_velGrad", 9, 0.5, false},
    {"vorticity", ".pts_velGrad", 9, 0.5, false},  {"caustic", ".pts_caustic", 1, -1, true},
};
const PtsSpec* pts_spec(const std::string& field) {
    for (const auto& s : kPts)
        if (field == s.field) return &s;
    return nullptr;
}

json::object read_side(const std::string& path) {
    auto v = read_json_file(path);
    if (!v || !v->is_object()) throw std::runtime_error(path + " cannot be read");
    return v->as_object();
}

double pts_redshift(const OutputSet& o, const json::object& side) {
    if (o.redshift) return *o.redshift;
    std::vector<std::string> snaps;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(o.dir, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (starts_with(n, "combined_") && ends_with(n, ".hdf5")) snaps.push_back(e.path().generic_string());
    }
    std::sort(snaps.begin(), snaps.end());
    if (!snaps.empty())
        if (auto z = header_value(snaps[0], "Redshift")) return *z;
    return num_at(side, "redshift", 0.0);
}

// one field of the plane as the launcher reads it (PointPlane._load): the central plane or the planes' mean, the
// sub-samples averaged (a mask: OR-ed), the velocity units scaled; (nv x nu x comps) values
std::vector<double> pts_load(const std::string& root, const json::object& side, const PtsSpec& s, bool central,
                             double redshift) {
    const int64_t nu = int_at(side, "nu", 0), nv = int_at(side, "nv", 0), planes = int_at(side, "planes", 1),
                  k = int_at(side, "supersample", 1);
    const int64_t NU = nu * k, NV = nv * k, per = NU * NV * s.comps, item = s.ints ? 4 : 8;
    const std::string file = root + s.ext;
    const int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error(file + " cannot be read");
    const struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } closes{fd};
    std::vector<double> acc(size_t(per), 0.0);
    std::vector<int64_t> bits(s.ints ? size_t(per) : 0, 0);
    std::vector<char> buf(size_t(per * item));
    const std::atomic<bool>* flag = cancel_flag();
    auto read_plane = [&](int64_t p) {                   // a megabyte at a time, side by side
        constexpr int64_t kPiece = int64_t(1) << 20;
        const int64_t bytes = per * item;
        side_by_side((bytes + kPiece - 1) / kPiece, 16, [&](int64_t q) {
            stop_if_cancelled();
            for (int64_t at = q * kPiece, end = std::min(bytes, at + kPiece); at < end;) {
                const ssize_t k = ::pread(fd, buf.data() + at, size_t(end - at), off_t(p * bytes + at));
                if (k <= 0) throw std::runtime_error(file + " is incomplete: run the hi-res slice again");
                at += k;
            }
        });
    };
    const bool slab = !central, mask = s.field == std::string("caustic"), ints = s.ints;
    const int64_t first = slab ? 0 : planes / 2, last = slab ? planes : planes / 2 + 1, row = NU * s.comps;
    for (int64_t p = first; p < last; p++) {
        read_plane(p);
#pragma omp parallel for schedule(static) if (per > (1 << 16))
        for (int64_t r = 0; r < NV; r++) {
            if (is_cancelled(flag)) continue;
            for (int64_t q = r * row; q < (r + 1) * row; q++) {
                if (ints) {
                    int32_t x;
                    std::memcpy(&x, buf.data() + 4 * q, 4);
                    if (mask) bits[size_t(q)] |= x;
                    else acc[size_t(q)] += double(x);
                } else {
                    double x;
                    std::memcpy(&x, buf.data() + 8 * q, 8);
                    acc[size_t(q)] += x;
                }
            }
        }
    }
    stop_if_cancelled();
    if (!mask && slab && planes > 1)
        for (auto& x : acc) x /= double(planes);
    // the sub-samples: k x k blocks (a mask: OR)
    const int comps = s.comps;
    std::vector<double> out(size_t(nu * nv * comps), 0.0);
#pragma omp parallel for schedule(static) if (per > (1 << 16))
    for (int64_t y = 0; y < nv; y++)
        for (int64_t x = 0; x < nu; x++)
            for (int c = 0; c < comps; c++) {
                double sum = 0;
                int64_t b = 0;
                for (int64_t i = 0; i < k; i++)
                    for (int64_t j = 0; j < k; j++) {
                        const size_t q = size_t(((y * k + i) * NU + (x * k + j)) * comps + c);
                        if (mask) b |= bits[q];
                        else sum += acc[q];
                    }
                out[size_t((y * nu + x) * comps + c)] = mask ? double(b) : (k > 1 ? sum / double(k * k) : sum);
            }
    if (s.exp >= 0) {
        const double f = std::pow(1.0 / (1.0 + redshift), s.exp);
        if (f != 1.0)
            for (auto& x : out) x *= f;
    }
    return out;
}

// ... kept for the next component of it: the last two files' (a map of vectors: the velocity and the density) while they
// are small, by the files as they are
std::mutex& g_pts_m = *new std::mutex;    // (never destroyed: a thread may still use it at exit)
using PtsValues = std::shared_ptr<const std::vector<double>>;
std::vector<std::pair<std::string, PtsValues>>& g_pts = *new std::vector<std::pair<std::string, PtsValues>>;
PtsValues pts_kept(const OutputSet& o, const std::string& sidecar, const json::object& side, const PtsSpec& s, bool central) {
    const double redshift = pts_redshift(o, side);
    const std::string key = file_identity(o.root + s.ext).value_or("") + "|" + file_identity(sidecar).value_or("") + "|" + s.ext +
                            "|" + std::to_string(s.exp) + (central ? "|central|" : "|") + std::to_string(redshift);
    {
        std::lock_guard<std::mutex> l(g_pts_m);
        for (const auto& [k, v] : g_pts)
            if (k == key) return v;
    }
    auto v = std::make_shared<const std::vector<double>>(pts_load(o.root, side, s, central, redshift));
    if (v->size() * sizeof(double) > size_t(256) << 20) return v;
    std::lock_guard<std::mutex> l(g_pts_m);
    if (g_pts.size() > 1) g_pts.erase(g_pts.begin());
    g_pts.emplace_back(key, v);
    return v;
}

std::vector<double> pts_quantity(const std::vector<double>& raw, const PtsSpec& s, const std::string& component,
                                 int64_t n) {
    std::vector<double> v(static_cast<size_t>(n));
    const std::string f = s.field;
#pragma omp parallel for schedule(static) if (n > (1 << 16))
    for (int64_t q = 0; q < n; q++) {
        const double* d = raw.data() + q * s.comps;
        double x;
        if (f == "dispersion") {
            x = d[0] + d[3] + d[5];
        } else if (f == "caustic") {
            x = (int64_t(d[0]) & 3) == 3 ? 1.0 : 0.0;
        } else if (f == "velocity") {
            if (component == "x" || component == "y" || component == "z") {
                x = d[component[0] - 'x'];
            } else {
                const double a = d[0] * d[0], b = d[1] * d[1], c = d[2] * d[2];
                x = std::sqrt(a + b + c);
            }
        } else if (f == "divergence") {
            x = d[0] + d[4] + d[8];
        } else if (f == "vorticity") {
            const double wx = d[5] - d[7], wy = d[6] - d[2], wz = d[1] - d[3];
            const double a = wx * wx, b = wy * wy, c = wz * wz;
            x = std::sqrt(a + b + c);
        } else if (f == "shear") {
            double sym[9];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) sym[i * 3 + j] = 0.5 * (d[i * 3 + j] + d[j * 3 + i]);
            const double div3 = (d[0] + d[4] + d[8]) / 3.0;
            for (int i = 0; i < 3; i++) sym[i * 4] -= div3;
            double sq[9];
            for (int i = 0; i < 9; i++) sq[i] = sym[i] * sym[i];
            double acc = 0;
            for (int i = 0; i < 9; i++) acc += sq[i];
            x = std::sqrt(acc);
        } else {
            x = d[0];
        }
        v[size_t(q)] = x;
    }
    return v;
}

// the (nv x nu) file-order values in the grid's orientation: rows along the smaller of the u, v axes
Plane oriented(Arr vu, int u_axis, int v_axis) {
    Arr a = u_axis < v_axis ? transposed(vu) : std::move(vu);
    Plane p = make_plane(a.rows, a.cols);
    p.v = std::move(a.v);
    return p;
}

}  // namespace

double HiresGeom::aspect() const {
    if (n0 <= 0 || n1 <= 0) return 1.0;
    const double w = (e0[1] - e0[0]) / double(n0), h = (e1[1] - e1[0]) / double(n1);
    return w > 0 && h > 0 ? h / w : 1.0;
}

// ------------------------------------------------------------------------------------------------ point planes
std::optional<std::string> pts_points_file(const OutputSet& o) {
    std::string path;
    if (auto sd = o.sidecar()) {
        const auto* v = sd->if_contains("sample_points");
        if (v && v->is_string() && !json_str(*v).empty()) path = json_str(*v);
    }
    if (path.empty()) {
        const std::string log = read_text(o.root + ".runlog");
        size_t a = 0;
        while (a < log.size()) {
            size_t e = log.find('\n', a);
            if (e == std::string::npos) e = log.size();
            std::string line = log.substr(a, e - a);
            a = e + 1;
            // the bold escape codes around it are no part of the command
            std::string clean;
            for (size_t i = 0; i < line.size(); i++) {
                if (line[i] == '\x1b') {
                    while (i < line.size() && line[i] != 'm') i++;
                    continue;
                }
                clean += line[i];
            }
            if (clean.rfind("RUNNING: ", 0) != 0) continue;
            const size_t k = clean.find("--sample-points");
            if (k == std::string::npos) break;
            size_t b = k + std::strlen("--sample-points");
            while (b < clean.size() && clean[b] == ' ') b++;
            size_t q = b;                                 // the unquoted path up to the next ' --'
            while (q < clean.size() && !(clean[q] == ' ' && clean.compare(q + 1, 2, "--") == 0)) q++;
            path = clean.substr(b, q - b);
            while (!path.empty() && (path.back() == ' ' || path.back() == '\r')) path.pop_back();
            break;
        }
    }
    if (path.empty()) return std::nullopt;
    if (!lamina_is_abs(path)) path = (fs::path(o.dir) / path).generic_string();
    return path;
}

int64_t drop_pts_planes() {
    std::lock_guard<std::mutex> l(g_pts_m);
    int64_t freed = 0;
    for (const auto& kept : g_pts) freed += int64_t(kept.second->size() * sizeof(double));
    free_later(g_pts);
    return freed;
}

std::vector<PtsEntry> find_pts_planes(const OutputSet& o, bool python) {
    const std::string den = o.root + ".pts_den";
    std::error_code ec;
    if (!fs::is_regular_file(den, ec)) return {};
    const auto size = int64_t(fs::file_size(den, ec));
    std::vector<std::string> cands;
    auto glob = [&](const fs::path& dir, auto&& pred) {
        std::vector<std::string> g;
        std::error_code e2;
        for (const auto& e : fs::directory_iterator(dir, e2)) {
            const std::string n = e.path().filename().generic_string();
            if (pred(n)) g.push_back(e.path().generic_string());
        }
        std::sort(g.begin(), g.end());
        cands.insert(cands.end(), g.begin(), g.end());
    };
    const fs::path dir(o.dir);
    glob(dir.parent_path(), [](const std::string& n) { return starts_with(n, "pointeval_plane_") && ends_with(n, ".json"); });
    glob(dir.parent_path(), [](const std::string& n) { return starts_with(n, "hires_plane_") && ends_with(n, ".json"); });
    glob(dir, [](const std::string& n) { return n.find("plane") != std::string::npos && ends_with(n, ".json"); });
    std::vector<PtsEntry> out;
    std::vector<std::string> seen;
    for (const auto& c : cands) {
        if (std::find(seen.begin(), seen.end(), c) != seen.end()) continue;
        seen.push_back(c);
        try {
            const auto d = read_side(c);
            const int64_t k = int_at(d, "supersample", 1);
            const int64_t n = json_int(d.at("planes")) * json_int(d.at("nu")) * k * json_int(d.at("nv")) * k;
            if (n * 8 != size) continue;
            PtsEntry e;
            e.sidecar = c;
            e.label = std::to_string(json_int(d.at("nu"))) + "×" + std::to_string(json_int(d.at("nv"))) + " " +
                      str_at(d, "axis", "?") + "-plane at " + fmt("%.1f", num_at(d, "center", 0.0)) + " Mpc (" +
                      fs::path(c).stem().generic_string() + ")";
            out.push_back(e);
        } catch (const std::exception&) {
            continue;
        }
    }
    if (python) return out;
    // choice 39: the plane the run's record names, when it is one of them
    if (auto pts = pts_points_file(o)) {
        fs::path side(*pts);
        side.replace_extension(".json");
        std::error_code e1;
        for (auto& e : out) {
            if (!fs::equivalent(e.sidecar, side, e1)) continue;
            e.named = true;
            std::error_code e2, e3;
            const auto tb = fs::last_write_time(*pts, e2), td = fs::last_write_time(den, e3);
            e.stale = !e2 && !e3 && tb > td;
            if (e.stale) e.label += ", out of date";
            return {e};
        }
    }
    return out;
}

std::vector<std::string> pts_fields(const OutputSet& o, const std::string& sidecar) {
    (void)sidecar;
    std::vector<std::string> out;
    for (const auto& s : kPts) {
        std::error_code ec;
        if (fs::is_regular_file(o.root + s.ext, ec)) out.push_back(s.field);
    }
    return out;
}

HiresPlane pts_plane(const OutputSet& o, const std::string& sidecar, const std::string& field,
                     const std::string& component, bool central, int64_t max_side, bool python) {
    const json::object side = read_side(sidecar);
    const PtsSpec* s = pts_spec(field);
    std::error_code ec;
    if (!s || !fs::is_regular_file(o.root + s->ext, ec))
        throw std::runtime_error("no " + o.field_label(field) + " in this hi-res slice" +
                                 (field == "divergence" || field == "shear" || field == "vorticity"
                                      ? ": tick Velocity gradient and run it again"
                                      : ""));
    const int64_t nu = int_at(side, "nu", 0), nv = int_at(side, "nv", 0), planes = int_at(side, "planes", 1);
    const bool use_central = python || central || planes <= 1;
    const auto raw = pts_kept(o, sidecar, side, *s, use_central);
    Arr a;
    a.rows = nv, a.cols = nu;
    a.v = pts_quantity(*raw, *s, component, nu * nv);
    int factor = 1;
    a = blocked(std::move(a), max_side, field == "caustic", false, false, python, factor);
    HiresPlane h;
    HiresGeom& g = h.geom;
    g.axis = axis_index(str_at(side, "axis", "z"));
    const int ua = axis_index(str_at(side, "u_axis", "x")), va = axis_index(str_at(side, "v_axis", "y"));
    h.plane = oriented(std::move(a), ua, va);
    const std::array<double, 2> eu{num_at(side, "u0"), num_at(side, "u1")}, ev{num_at(side, "v0"), num_at(side, "v1")};
    g.rest = {std::min(ua, va), std::max(ua, va)};
    g.e0 = ua < va ? eu : ev;
    g.e1 = ua < va ? ev : eu;
    g.n0 = ua < va ? nu : nv;
    g.n1 = ua < va ? nv : nu;
    g.center = num_at(side, "center");
    g.factor = factor;
    g.sidecar = sidecar;
    g.planes = planes;
    g.supersample = int_at(side, "supersample", 1);
    g.thickness = num_at(side, "thickness");
    g.slab = !use_central && planes > 1;
    g.nu = nu, g.nv = nv;
    return h;
}

// ------------------------------------------------------------------------------------------------ stacks
bool is_stack(const std::string& data) { return starts_with(data, kStackPrefix); }

namespace {
std::mutex& g_open_m = *new std::mutex;   // (never destroyed: a thread may still use it at exit)
std::map<std::string, std::pair<int64_t, std::shared_ptr<const PointStack>>>& g_open =
    *new std::map<std::string, std::pair<int64_t, std::shared_ptr<const PointStack>>>;

std::string stack_path(const std::string& data) {
    return is_stack(data) ? data.substr(std::strlen(kStackPrefix)) : data;
}

// (lo, hi, cells) of the stack along axis a
std::tuple<double, double, int64_t> span(const PointStack& st, int a) {
    const auto& s = st.side;
    if (a == axis_index(st.axis)) return {num_at(s, "w0"), num_at(s, "w1"), st.slices};
    if (a == axis_index(str_at(s, "u_axis"))) return {num_at(s, "u0"), num_at(s, "u1"), st.nu};
    return {num_at(s, "v0"), num_at(s, "v1"), st.nv};
}

double position_of(const PointStack& st, int64_t k, int a) {
    const auto [lo, hi, n] = span(st, a);
    k = std::clamp<int64_t>(k, 0, n - 1);
    if (a == axis_index(st.axis)) return st.coords[size_t(k)];
    return lo + (double(k) + 0.5) * (hi - lo) / double(n);
}

const std::map<std::string, std::string>& stack_map() {
    static const std::map<std::string, std::string> m{{"density", "density"},     {"streams", "streams"},
                                                      {"velocity", "velocity"},   {"dispersion", "dispTrace"},
                                                      {"divergence", "velDiv"},   {"caustic", "caustic"}};
    return m;
}

// a stack field's values -> the map's quantity, float32 as the stack stores it (explore_stack._to_map)
// 'rows' > 0: the raw values are rows x (n / rows) and come out transposed (in squares of 64: no copy in between)
std::vector<double> to_map(const std::vector<float>& raw, const std::string& field, const std::string& component,
                           int comps, int64_t rows = 0) {
    const int64_t n = int64_t(raw.size() / size_t(comps));
    std::vector<double> v(static_cast<size_t>(n));
    const float* in = raw.data();
    double* out = v.data();
    // the quantity chosen once, not per value (a string compared 16 million times cost more than the read)
    const int kind = field == "dispersion" ? 1 : field == "caustic" ? 2 : comps != 3 ? 0
                   : component == "x" || component == "y" || component == "z" ? 3 : 4;
    const int c0 = kind == 3 ? component[0] - 'x' : 0;
    auto value = [&](int64_t q) -> double {
        const float* d = in + q * comps;
        switch (kind) {
            case 1:
                return double(d[0] * d[0]);
            case 2:
                return (int64_t(d[0]) & 3) == 3 ? 1.0 : 0.0;
            case 3:
                return d[c0];
            case 4: {
                const float a = d[0] * d[0], b = d[1] * d[1], c = d[2] * d[2];
                float s = a;
                s += b;
                s += c;
                return std::sqrt(s);
            }
            default:
                return d[0];
        }
    };
    if (rows > 0) {
        const int64_t cols = n / rows;
        constexpr int64_t B = 64;
        const int64_t tr = (rows + B - 1) / B, tc = (cols + B - 1) / B;
#pragma omp parallel for schedule(static) if (n > (1 << 18))
        for (int64_t t = 0; t < tr * tc; t++) {
            const int64_t r0 = (t / tc) * B, c0b = (t % tc) * B;
            const int64_t r1 = std::min(rows, r0 + B), c1 = std::min(cols, c0b + B);
            for (int64_t r = r0; r < r1; r++)
                for (int64_t c = c0b; c < c1; c++) out[c * rows + r] = value(r * cols + c);
        }
        return v;
    }
#pragma omp parallel for schedule(static) if (n > (1 << 18))
    for (int64_t q = 0; q < n; q++) {
        const float* d = in + q * comps;
        switch (kind) {
            case 1: {
                const float s = d[0] * d[0];
                out[q] = s;
                break;
            }
            case 2:
                out[q] = (int64_t(d[0]) & 3) == 3 ? 1.0 : 0.0;
                break;
            case 3:
                out[q] = d[c0];
                break;
            case 4: {
                const float a = d[0] * d[0], b = d[1] * d[1], c = d[2] * d[2];
                float s = a;
                s += b;
                s += c;
                out[q] = std::sqrt(s);
                break;
            }
            default:
                out[q] = d[0];
        }
    }
    return v;
}
}  // namespace

std::shared_ptr<const PointStack> open_stack(const std::string& data) {
    const std::string path = stack_path(data);
    std::error_code ec;
    const auto t = fs::last_write_time(fs::path(path) / "stack.json", ec);
    if (ec) throw std::runtime_error(path + " is not a slice stack");
    const auto mt = static_cast<long long>(t.time_since_epoch().count());
    std::lock_guard<std::mutex> l(g_open_m);
    auto it = g_open.find(path);
    if (it != g_open.end() && it->second.first == mt) return it->second.second;
    auto st = std::make_shared<const PointStack>(path);
    g_open[path] = {mt, st};
    return st;
}

std::string stack_kind(const PointStack& st) { return st.method == "exact" ? "exact stack" : "point stack"; }

std::vector<std::string> stack_files(const std::string& data, const std::string& field) {
    try {
        const std::string folder = open_stack(data)->path;
        const StackField* sf = stack_field(stack_field_of(field));
        return {folder + "/stack.json", folder + "/done.u8", folder + "/streams.u16.over",
                folder + "/" + (sf ? sf->file : "")};
    } catch (const std::exception&) {
        return {data};                          // (gone, or not to be read)
    }
}

std::string stack_field_of(const std::string& field) {
    const auto it = stack_map().find(field);
    return it == stack_map().end() ? "" : it->second;
}

std::vector<std::string> stack_explore_fields(const PointStack& st) {
    std::vector<std::string> out;
    for (const char* f : {"density", "streams", "velocity", "dispersion", "divergence", "caustic"})
        if (st.has(stack_field_of(f))) out.push_back(f);
    return out;
}

std::vector<std::string> snapshot_dirs(const OutputSet& o, const std::vector<std::string>& roots) {
    const fs::path own(o.dir);
    std::vector<fs::path> c{own};
    for (const auto& r : roots) {
        c.push_back(fs::path(r) / own.parent_path().parent_path().filename() / own.parent_path().filename() /
                    own.filename());
        c.push_back(fs::path(r) / own.parent_path().filename() / own.filename());
    }
    std::vector<std::string> out, seen;
    for (const auto& d : c) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        const auto key = fs::canonical(d, ec);
        if (ec) continue;
        if (std::find(seen.begin(), seen.end(), key.generic_string()) != seen.end()) continue;
        seen.push_back(key.generic_string());
        out.push_back(d.generic_string());
    }
    return out;
}

std::vector<std::pair<std::string, std::string>> stack_entries(const OutputSet& o, const std::vector<std::string>& roots) {
    if (o.dim != 3) return {};
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& d : snapshot_dirs(o, roots)) {
        std::vector<std::string> folders;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(d, ec)) {
            const std::string n = e.path().filename().generic_string();
            if (starts_with(n, "pointeval_stack_") || starts_with(n, "exact_stack_")) folders.push_back(e.path().generic_string());
        }
        std::sort(folders.begin(), folders.end());
        for (const auto& f : folders) {
            std::shared_ptr<const PointStack> st;
            try {
                st = std::make_shared<const PointStack>(f);
            } catch (const std::exception&) {
                continue;
            }
            int64_t n = 0;
            for (auto b : st->done()) n += b;
            std::string where;
            const fs::path p(f);
            if (p.parent_path() != fs::path(o.dir)) {
                std::vector<std::string> parts;
                for (const auto& x : p) parts.push_back(x.generic_string());
                where = parts.size() > 2 && parts[1] == "Volumes" ? ", on " + parts[2]
                                                                   : ", in " + p.parent_path().generic_string();
            }
            out.emplace_back(std::to_string(st->nu) + "×" + std::to_string(st->nv) + " " + stack_kind(*st) + ", " +
                                 std::to_string(st->slices) + " " + st->axis + "-slices" +
                                 (n == st->slices ? "" : " (" + std::to_string(n) + " written)") + where,
                             kStackPrefix + f);
        }
    }
    return out;
}

int stack_axis_of(const std::string& data) { return axis_index(open_stack(data)->axis); }

int64_t stack_cells(const std::string& data, int axis) { return std::get<2>(span(*open_stack(data), axis)); }

double stack_position(const std::string& data, int64_t k, int axis) { return position_of(*open_stack(data), k, axis); }

int64_t stack_index_at(const std::string& data, double pos, int axis) {
    const auto st = open_stack(data);
    if (axis == axis_index(st->axis)) return st->index_of(pos);
    const auto [lo, hi, n] = span(*st, axis);
    return std::clamp<int64_t>(int64_t(std::floor((pos - lo) / (hi - lo) * double(n))), 0, n - 1);
}

int64_t stack_grid_index(const OutputSet& o, const std::string& data, int64_t k, int axis) {
    const double w = stack_position(data, k, axis);
    const auto lo = o.lo(), len = o.length();
    return std::clamp<int64_t>(int64_t(std::floor((w - lo[size_t(axis)]) / len[size_t(axis)] * double(o.n))), 0, o.n - 1);
}

int64_t stack_index_for(const OutputSet& o, const std::string& data, int64_t index, int axis) {
    const auto lo = o.lo(), len = o.length();
    return stack_index_at(data, lo[size_t(axis)] + (double(index) + 0.5) * len[size_t(axis)] / double(o.n), axis);
}

double stack_fraction(const std::string& data, int64_t k, int axis) {
    const auto st = open_stack(data);
    const auto [lo, hi, n] = span(*st, axis);
    (void)n;
    const double box = num_at(st->side, "box", 0.0) ? num_at(st->side, "box", 0.0) : hi - lo;
    return box > 0 ? position_of(*st, k, axis) / box : 0.5;
}

HiresGeom stack_geom(const PointStack& st, int64_t k, int a) {
    const auto& s = st.side;
    const int own = axis_index(st.axis), ua = axis_index(str_at(s, "u_axis")), va = axis_index(str_at(s, "v_axis"));
    HiresGeom g;
    g.axis = a;
    g.stack = st.method;
    g.stack_axis = st.axis;
    g.slice = k;
    g.slices = std::get<2>(span(st, a));
    g.spacing = (num_at(s, "w1") - num_at(s, "w0")) / double(st.slices);
    g.center = position_of(st, k, a);
    int r0 = -1, r1 = -1;
    for (int b = 0; b < 3; b++)
        if (b != a) (r0 < 0 ? r0 : r1) = b;
    g.rest = {r0, r1};
    const auto [a0, b0, n0] = span(st, r0);
    const auto [a1, b1, n1] = span(st, r1);
    g.e0 = {a0, b0}, g.e1 = {a1, b1};
    g.n0 = n0, g.n1 = n1;
    if (a == own) {
        g.nu = st.nu, g.nv = st.nv;
        (void)ua, (void)va;
    } else {
        const auto [lo, hi, n] = span(st, a);
        g.cut = true;
        g.nu = n0, g.nv = n1;
        g.cell = {(b0 - a0) / double(n0), (b1 - a1) / double(n1), (hi - lo) / double(n)};
    }
    return g;
}

HiresPlane stack_plane(const std::string& data, int64_t k, const std::string& field, const std::string& component,
                       int a, int64_t max_side, bool python) {
    const auto stp = open_stack(data);
    const PointStack& st = *stp;
    const int own = axis_index(st.axis);
    const int64_t n = std::get<2>(span(st, a));
    if (k < 0 || k >= n)
        throw std::runtime_error(std::string("the stack has ") + kAxes[a] + " cells 0.." + std::to_string(n - 1) +
                                 ", not " + std::to_string(k));
    const std::string name = stack_field_of(field);
    if (name.empty() || !st.has(name)) {
        std::string held;
        for (const auto& [f, sname] : std::vector<std::pair<std::string, std::string>>{
                 {"density", "density"}, {"streams", "streams"}, {"velocity", "velocity"},
                 {"dispersion", "dispTrace"}, {"divergence", "velDiv"}, {"caustic", "caustic"}})
            if (st.has(sname)) held += (held.empty() ? "" : ", ") + field_label_base(f);
        std::string f = field;
        std::replace(f.begin(), f.end(), '_', ' ');
        throw std::runtime_error("no " + f + " in this stack: it has " + held);
    }
    const StackField* sf = stack_field(name);
    const auto done = st.done();
    int64_t written = 0;
    for (auto b : done) written += b;
    const bool mask = field == "caustic";
    HiresPlane h;
    h.geom = stack_geom(st, k, a);
    Arr arr;
    int factor = 1;
    const int ua = axis_index(str_at(st.side, "u_axis")), va = axis_index(str_at(st.side, "v_axis"));
    if (a == own) {
        if (!done[size_t(k)])
            throw std::runtime_error("slice " + std::to_string(k + 1) + " is not written yet (" + std::to_string(written) +
                                     " of " + std::to_string(st.slices) + " are)");
        arr.rows = st.nv, arr.cols = st.nu;
        const int64_t f = std::max<int64_t>(1, int64_t(std::ceil(double(std::max(arr.rows, arr.cols)) /
                                                                 double(std::max<int64_t>(1, max_side)))));
        if (f == 1 && ua < va) {         // whole and turned (oriented): converted straight into the grid's orientation
            factor = 1;
            h.plane = make_plane(st.nu, st.nv);
            h.plane.v = to_map(st.slice(name, k), field, component, sf->comps, st.nv);
        } else {
            arr.v = to_map(st.slice(name, k), field, component, sf->comps);
            arr = blocked(std::move(arr), max_side, mask, true, true, python, factor);
            h.plane = oriented(std::move(arr), ua, va);
        }
    } else {
        if (written == 0)
            throw std::runtime_error("no slice of this stack is written yet");
        int other;
        std::vector<float> raw;
        if (a == ua) {                                       // fixed u: (slices, nv)
            const char* slow = std::getenv("LAMINA_SLOW_COLUMN");   // (tests: a lower limit)
            const int64_t limit = slow && std::atoll(slow) > 0 ? std::atoll(slow) : kSlowColumn;
            if (!st.columns_ready(name) && st.column_cost(name) > limit)
                throw NoColumnCopy(std::string(kAxes[a] == 'x' ? "an " : "a ") + kAxes[a] +
                                   "-plane reads the whole " + gb::disk(double(st.column_cost(name))) +
                                   " file without its column copy: make the copy, or look along " +
                                   str_at(st.side, "v_axis") + " or " + st.axis);
            raw = st.column(name, k);
            other = va;
            arr.cols = st.nv;
        } else {                                             // fixed v: (slices, nu)
            raw = st.row(name, k);
            other = ua;
            arr.cols = st.nu;
        }
        arr.rows = st.slices;
        arr.v = to_map(raw, field, component, sf->comps);
        for (int64_t s = 0; s < st.slices; s++)
            if (!done[size_t(s)])
                for (int64_t c = 0; c < arr.cols; c++) arr.v[size_t(s * arr.cols + c)] = kNaN;
        if (own > other) arr = transposed(arr);
        arr = blocked(std::move(arr), max_side, mask, true, true, python, factor);
        if (python) {                                        // explore_stack._square: cells repeated to square pixels
            const double d0 = (h.geom.e0[1] - h.geom.e0[0]) / double(arr.rows);
            const double d1 = (h.geom.e1[1] - h.geom.e1[0]) / double(arr.cols);
            int64_t r0 = 1, r1 = 1;
            if (d0 > 1.5 * d1) r0 = int64_t(std::nearbyint(d0 / d1));     // (Python round: half to even)
            else if (d1 > 1.5 * d0) r1 = int64_t(std::nearbyint(d1 / d0));
            if (r0 > 1 || r1 > 1) {
                Arr sq;
                sq.rows = arr.rows * r0, sq.cols = arr.cols * r1;
                sq.v.resize(size_t(sq.rows * sq.cols));
                for (int64_t r = 0; r < sq.rows; r++)
                    for (int64_t c = 0; c < sq.cols; c++)
                        sq.v[size_t(r * sq.cols + c)] = arr.v[size_t((r / r0) * arr.cols + c / r1)];
                arr = std::move(sq);
            }
        }
        h.plane = make_plane(arr.rows, arr.cols);
        h.plane.v = std::move(arr.v);
    }
    h.geom.factor = factor;
    return h;
}

std::optional<std::pair<double, double>> stack_range(const std::string& data, const std::string& field,
                                                     const std::string& component, bool log, double clip,
                                                     bool symmetric) {
    const auto st = open_stack(data);
    const auto done = st->done();
    std::vector<int64_t> ks;
    for (int64_t k = 0; k < st->slices; k++)
        if (done[size_t(k)]) ks.push_back(k);
    if (ks.empty()) return std::nullopt;
    std::vector<int64_t> pick;
    const size_t m = std::min<size_t>(16, ks.size());
    for (size_t i = 0; i < m; i++) pick.push_back(ks[(i * 2 + 1) * ks.size() / (2 * m)]);
    std::vector<double> all;
    for (int64_t k : pick) {
        stop_if_cancelled();
        const auto h = stack_plane(data, k, field, component, axis_index(st->axis), 512);
        for (double x : h.plane.v)
            if (!std::isnan(x)) all.push_back(x);
    }
    if (all.empty()) return std::nullopt;
    return value_range(all, log, clip, 100.0 - clip, symmetric, true);
}

// ------------------------------------------------------------------------------------------------ texts
std::string hires_where(const HiresGeom& g) {
    const std::string shown =
        g.factor > 1 ? " (shown " + std::to_string(g.factor) + "×" + std::to_string(g.factor) + "-averaged)" : "";
    const std::string at = std::string(1, kAxes[g.axis]) + " = " + fmt("%.2f", g.center) + " Mpc · ";
    const std::string size = std::to_string(g.nu) + "×" + std::to_string(g.nv);
    if (g.stack.empty())
        return at + "hi-res slice, " + size + " pixels" + shown +
               (g.slab ? " · mean over " + fmt("%.2f", g.thickness) + " Mpc" : "");
    const bool exact = g.stack == "exact";
    const std::string of = std::to_string(g.slice + 1) + " of " + std::to_string(g.slices) + " · " + size + (exact ? " cells" : " pixels");
    if (g.cut) {
        const std::string sides = fmt("%.0f", g.cell[0] * 1000) + "×" + fmt("%.0f", g.cell[1] * 1000);
        return at + g.stack + " stack, " + of +
               (exact ? " of " + sides + "×" + fmt("%.0f", g.cell[2] * 1000) + " kpc" : ", " + sides + " kpc apart") + shown;
    }
    return at + g.stack + " stack, slice " + of + (exact ? ", " + fmt("%.0f", g.spacing * 1000) + " kpc slab" : "") + shown;
}

std::string hires_stem(const HiresGeom& g) {
    if (!g.stack.empty())
        return g.stack + "-stack" + std::to_string(g.nu) + "x" + std::to_string(g.nv) + "x" + std::to_string(g.slices) +
               "-slice" + std::to_string(g.slice);
    return "hires" + std::to_string(g.nu) + "x" + std::to_string(g.nv) + (g.slab ? "-slab" + std::to_string(g.planes) : "");
}

}  // namespace lamina::explore
