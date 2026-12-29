#include "grid_input.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include "../posix_compat.h"

#include <boost/json.hpp>
#include <hdf5.h>

#include "../field_table.h"
#include "fieldset.h"
#include "h5util.h"
#include "numpy_ops.h"

namespace fs = std::filesystem;
namespace json = boost::json;

namespace lamina {

namespace {

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }

std::vector<int64_t> stamp_of(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return {};
#ifdef __APPLE__
    const int64_t ns = int64_t(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
    const int64_t ns = int64_t(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
    return {int64_t(st.st_size), ns};
}

std::optional<json::value> read_json(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return std::nullopt;
    std::stringstream ss;
    ss << f.rdbuf();
    boost::system::error_code ec;
    json::value v = parse_json(ss.str(), ec);
    if (ec) return std::nullopt;
    return v;
}

double num(const json::value& v) {
    if (v.is_double()) return v.as_double();
    if (v.is_int64()) return double(v.as_int64());
    if (v.is_uint64()) return double(v.as_uint64());
    fail("a number was expected in the sidecar");
}

std::vector<double> nums(const json::value* v) {
    std::vector<double> out;
    if (v && v->is_array())
        for (const auto& x : v->as_array()) out.push_back(num(x));
    return out;
}

// An attribute of an HDF5 snapshot's Header group (first element), or nullopt.
std::optional<double> header_attr(const std::string& file, const char* name, int index = 0) {
    H5E_auto2_t fn;
    void* data;
    H5Eget_auto2(H5E_DEFAULT, &fn, &data);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    std::optional<double> out;
    const hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f >= 0) {
        if (H5Aexists_by_name(f, "Header", name, H5P_DEFAULT) > 0) {
            const hid_t a = H5Aopen_by_name(f, "Header", name, H5P_DEFAULT, H5P_DEFAULT);
            const hid_t sp = H5Aget_space(a);
            const hssize_t n = H5Sget_simple_extent_npoints(sp);
            std::vector<double> v(size_t(std::max<hssize_t>(n, 1)));
            if (H5Aread(a, H5T_NATIVE_DOUBLE, v.data()) >= 0 && index < int(v.size())) out = v[size_t(index)];
            H5Sclose(sp);
            H5Aclose(a);
        }
        H5Fclose(f);
    }
    H5Eset_auto2(H5E_DEFAULT, fn, data);
    return out;
}

bool hdf5_readable(const std::string& file) {
    H5E_auto2_t fn;
    void* data;
    H5Eget_auto2(H5E_DEFAULT, &fn, &data);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    const hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f >= 0) H5Fclose(f);
    H5Eset_auto2(H5E_DEFAULT, fn, data);
    return f >= 0;
}

bool header_has(const std::string& file, const char* name) {
    H5E_auto2_t fn;
    void* data;
    H5Eget_auto2(H5E_DEFAULT, &fn, &data);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    bool out = false;
    const hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f >= 0) {
        out = H5Aexists_by_name(f, "Header", name, H5P_DEFAULT) > 0;
        H5Fclose(f);
    }
    H5Eset_auto2(H5E_DEFAULT, fn, data);
    return out;
}

std::string first_combined(const fs::path& dir) {
    std::vector<std::string> found;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string nm = e.path().filename().generic_string();
        if (nm.rfind("combined_", 0) == 0 && nm.size() > 5 && nm.substr(nm.size() - 5) == ".hdf5") found.push_back(e.path().generic_string());
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? "" : found.front();
}

std::string existing(const std::string& root, const std::vector<std::string>& suffixes) {
    for (const auto& s : suffixes) {
        const std::string p = root + "." + s;
        if (fs::is_regular_file(p)) return p;
    }
    return "";
}

// n with n^dim * ncomp * bytes == size, or 0.
int64_t side_of(uintmax_t size, int dim, int ncomp, int bytes) {
    const double cells = double(size) / double(ncomp * bytes);
    const int64_t n = int64_t(std::llround(std::pow(cells, 1.0 / dim)));
    for (int64_t m = std::max<int64_t>(n - 1, 1); m <= n + 1; m++) {
        uintmax_t c = uintmax_t(ncomp * bytes);
        for (int a = 0; a < dim; a++) c *= uintmax_t(m);
        if (c == size) return m;
    }
    return 0;
}

// One file of planes (along its slowest axis), values as double. Any thread may read.
struct PlaneFile {
    std::string path;
    int fd = -1;
    int bytes = 4;                    // 4: float32, 8: float64, 2: uint16
    uint64_t plane_values = 0;
    PlaneFile(const std::string& p, int b, uint64_t pv) : path(p), bytes(b), plane_values(pv) {
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) fail("cannot open " + p);
    }
    ~PlaneFile() {
        if (fd >= 0) ::close(fd);
    }
    PlaneFile(const PlaneFile&) = delete;
    PlaneFile& operator=(const PlaneFile&) = delete;
    // 'count' bytes from 'offset'; false when the file is too short or cannot be read
    bool read_bytes(uint64_t offset, void* dst, size_t count) const {
        for (size_t got = 0; got < count;) {
            const ssize_t r = ::pread(fd, static_cast<char*>(dst) + got, std::min(count - got, size_t(1) << 30), off_t(offset + got));
            if (r <= 0) return false;
            got += size_t(r);
        }
        return true;
    }
    void read(int64_t plane, std::vector<double>& out) const {
        thread_local std::vector<unsigned char> raw;
        raw.resize(size_t(plane_values) * size_t(bytes));
        if (!read_bytes(uint64_t(plane) * raw.size(), raw.data(), raw.size())) fail("cannot read " + path);
        out.resize(size_t(plane_values));
        if (bytes == 4) {
            const float* v = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0; i < out.size(); i++) out[i] = double(v[i]);
        } else if (bytes == 8) {
            const double* v = reinterpret_cast<const double*>(raw.data());
            for (size_t i = 0; i < out.size(); i++) out[i] = v[i];
        } else {
            const uint16_t* v = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < out.size(); i++) out[i] = double(v[i]);
        }
    }
};

// body(i) for i < n on every thread; the first exception of any is thrown on
template <class Body>
void each(int64_t n, const Body& body) {
    std::exception_ptr first;
    std::atomic<bool> failed{false};
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t i = 0; i < n; i++) {
        if (failed) continue;
        try {
            body(i);
        } catch (...) {
#pragma omp critical(lamina_grid_input)
            if (!failed.exchange(true)) first = std::current_exception();
        }
    }
    if (first) std::rethrow_exception(first);
}

// A float32 file as it is into v, 'then(values, count)' called on each part read.
template <class Then>
void read_into(const PlaneFile& f, std::vector<float>& v, const Then& then) {
    constexpr int64_t kPart = int64_t(1) << 21;      // values: 8 MB a read
    const int64_t size = int64_t(v.size());
    each((size + kPart - 1) / kPart, [&](int64_t p) {
        float* const at = v.data() + p * kPart;
        const int64_t count = std::min(kPart, size - p * kPart);
        if (!f.read_bytes(uint64_t(p * kPart) * 4, at, size_t(count) * 4)) fail("cannot read " + f.path);
        then(at, count);
    });
}
template <class Then>
Grid<float> read_whole(const PlaneFile& f, int dim, int64_t n, const Then& then) {
    Grid<float> g = large_grid<float>(dim, n, n, dim == 3 ? n : 1);
    read_into(f, g.v, then);
    return g;
}

enum class Reduce { mean, any };   // any: a block is 1 where any of its cells is non-zero

// Averages (or ORs) k^dim blocks of a grid whose planes (along axis 0 of the stored layout) come from 'plane' (called on
// several threads), into a grid of the output's frame; 'place' maps (plane, row, col) of the coarse stored layout to the
// output's (x, y, z).
Grid<float> reduce_blocks(int dim, int64_t planes, int64_t rows, int64_t cols, int k, Reduce op,
                          const std::function<void(int64_t, std::vector<double>&)>& plane,
                          const std::function<Cell(int64_t, int64_t, int64_t)>& place, const Cell& out_dims) {
    const int64_t mp = planes / k, mr = dim == 3 ? rows / k : 1, mc = cols / k;
    Grid<float> out = large_grid<float>(dim, out_dims[0], out_dims[1], out_dims[2]);
    const double inv = 1.0 / std::pow(double(k), dim);
    each(mp, [&](int64_t p) {
        thread_local std::vector<double> acc, buf;
        acc.assign(size_t(mr * mc), 0.0);
        for (int64_t q = 0; q < k; q++) {
            plane(p * k + q, buf);
            for (int64_t r = 0; r < mr * (dim == 3 ? k : 1); r++) {
                const double* v = &buf[size_t(r * cols)];
                double* a = &acc[size_t((dim == 3 ? r / k : 0) * mc)];
                for (int64_t c = 0; c < mc; c++)
                    for (int64_t t = 0; t < k; t++, v++) {
                        if (op == Reduce::mean) a[c] += *v;
                        else if (*v != 0.0) a[c] = 1.0;
                    }
            }
        }
        for (int64_t r = 0; r < mr; r++) {
            const Cell x0 = place(p, r, 0), x1 = place(p, r, mc > 1 ? 1 : 0);
            float* const to = &out.v[size_t(out.idx(x0[0], x0[1], x0[2]))];
            const int64_t step = out.idx(x1[0], x1[1], x1[2]) - out.idx(x0[0], x0[1], x0[2]);
            for (int64_t c = 0; c < mc; c++) {
                const double a = acc[size_t(r * mc + c)];
                to[c * step] = float(op == Reduce::mean ? (k == 1 ? a : a * inv) : a);
            }
        }
    });
    return out;
}

const json::object* stack_sidecar(const fs::path& dir, json::value& keep) {
    auto v = read_json(dir / "stack.json");
    if (!v || !v->is_object()) fail((dir / "stack.json").generic_string() + " cannot be read");
    keep = *v;
    return &keep.as_object();
}

int axis_index(const std::string& a) { return a == "x" ? 0 : a == "y" ? 1 : 2; }

double scale_of_mean(double mean, double rho_bar) {
    if (mean > 0.2 && mean < 5.0) return 1.0;
    if (rho_bar > 0 && mean / rho_bar > 0.2 && mean / rho_bar < 5.0) return rho_bar;
    fail("the density grid's mean " + std::to_string(mean) + " is neither rho/rho_bar (~1) nor a known rho_bar");
}

// the convention: rho/rho_bar (mean ~1) or physical (mean ~rho_bar), from the sum of every kSample'th value as FieldSet
// does. Returns what the stored values are divided by.
constexpr int64_t kSample = 997;
double density_scale(const OutputInput& in, double sum, int64_t cnt) {
    return scale_of_mean(cnt ? sum / double(cnt) : 1.0, in.rho_bar);
}
// ... taken as the planes are read (each once, by any thread)
struct Samples {
    int64_t plane;
    std::vector<double> v;
    Samples(int64_t planes, uint64_t per) : plane(int64_t(per)), v(size_t((planes * int64_t(per) + kSample - 1) / kSample)) {}
    bool any(int64_t pl) const { return (pl * plane + kSample - 1) / kSample * kSample < (pl + 1) * plane; }
    void take(int64_t pl, const std::vector<double>& buf) {
        const int64_t lo = pl * plane, hi = lo + plane;
        for (int64_t next = (lo + kSample - 1) / kSample; next * kSample < hi; next++) v[size_t(next)] = buf[size_t(next * kSample - lo)];
    }
    double scale(const OutputInput& in) const {
        double sum = 0.0;
        for (const double x : v) sum += x;
        return density_scale(in, sum, int64_t(v.size()));
    }
};
double density_scale(const OutputInput& in, const PlaneFile& f, uint64_t plane) {
    Samples s(in.n, plane);
    each(in.n, [&](int64_t pl) {
        thread_local std::vector<double> buf;
        if (s.any(pl)) f.read(pl, buf), s.take(pl, buf);
    });
    return s.scale(in);
}
// ... of the grids read here: a slab of one of them needs no pass over the whole file for it
std::mutex g_scales_lock;
std::map<std::string, std::pair<std::vector<int64_t>, double>> g_scales;      // by file, with its stamp
double keep_scale(const OutputInput& in, double scale) {
    std::lock_guard<std::mutex> l(g_scales_lock);
    g_scales[in.density_path] = {in.stamp, scale};
    return scale;
}
std::optional<double> kept_scale(const OutputInput& in) {
    std::lock_guard<std::mutex> l(g_scales_lock);
    const auto it = g_scales.find(in.density_path);
    return it != g_scales.end() && it->second.first == in.stamp ? std::optional(it->second.second) : std::nullopt;
}

}  // namespace

std::string OutputInput::field_path(const std::string& field) const {
    if (kind == "stack") {
        const char* f = field == "density" ? "density.f32" : field == "divergence" ? "velDiv.f32"
                      : field == "streams" ? "streams.u16" : "";
        if (!*f) return "";
        const fs::path p = fs::path(root) / f;
        return fs::is_regular_file(p) ? p.generic_string() : "";
    }
    if (field == "density") return existing(root, {"a_den", "den"});
    if (field == "divergence") return existing(root, {"a_velDiv", "velDiv"});
    if (field == "streams") return existing(root, {"a_streams", "streams"});
    if (field == "hidden_streams") return existing(root, {"a_hidden_streams", "hidden_streams"});
    if (field == "velocity") return existing(root, {"a_vel", "vel"});
    if (field == "dispersion") return existing(root, {"a_velDisp", "velDisp"});
    if (field == "mass_flux_divergence") return existing(root, {"a_massFluxDiv", "massFluxDiv"});
    if (field == "scalar") return existing(root, {"a_scalar", "scalar"});
    if (field == "caustic_class") return existing(root, {"causticClass", "a_causticClass"});
    if (field == "cell_streams") return existing(root, {"a_cellStreams", "cellStreams"});
    for (const auto& r : fieldtable::kRows)          // (a mean row shares its run field's name)
        if (r.group != fieldtable::kMean && field == r.name) return existing(root, {"a_" + std::string(r.suffix), r.suffix});
    return "";
}

std::vector<std::string> snapshot_files(const OutputInput& in) {
    std::vector<std::string> files, there;
    if (const auto side = read_json(in.root + ".gui.json"); side && side->is_object())
        if (const json::value* file = side->as_object().if_contains("input_file"); file && file->is_string()) files.push_back(json::value_to<std::string>(*file));
    files.push_back(first_combined_in(fs::path(in.root).parent_path().generic_string()));
    std::error_code ec;
    for (const std::string& f : files)
        if (fs::is_regular_file(f, ec)) there.push_back(f);
    return there;
}

OutputInput find_output(const std::string& path_in, const InputOverrides& ov) {
    OutputInput in;
    fs::path p = path_in;
    std::error_code ec;
    if (fs::is_directory(p) && fs::is_regular_file(p / "stack.json")) {
        // ---- a slice stack ----
        in.kind = "stack";
        in.root = fs::absolute(p).lexically_normal().generic_string();
        json::value keep;
        const json::object& s = *stack_sidecar(p, keep);
        if (!s.contains("format") || json::value_to<std::string>(s.at("format")) != "lamina-pointstack-1")
            fail(in.root + "/stack.json is not a lamina-pointstack-1 sidecar");
        in.stack_axis = json::value_to<std::string>(s.at("axis"));
        in.slices = int64_t(num(s.at("slices")));
        in.nv = int64_t(num(s.at("nv")));
        in.nu = int64_t(num(s.at("nu")));
        const double u0 = num(s.at("u0")), u1 = num(s.at("u1")), v0 = num(s.at("v0")), v1 = num(s.at("v1"));
        const double w0 = num(s.at("w0")), w1 = num(s.at("w1"));
        in.density_path = in.field_path("density");
        if (in.density_path.empty()) fail("the stack " + in.root + " holds no density");
        const std::vector<uint8_t> done = [&] {
            std::vector<uint8_t> d(size_t(in.slices), 0);
            FILE* f = std::fopen((p / "done.u8").generic_string().c_str(), "rb");
            if (f) {
                const size_t got = std::fread(d.data(), 1, d.size(), f);
                (void)got;
                std::fclose(f);
            }
            return d;
        }();
        int64_t finished = 0;
        for (auto b : done) finished += b ? 1 : 0;
        if (finished < in.slices)
            fail("the stack is not finished: " + std::to_string(finished) + " of " + std::to_string(in.slices) + " slices");
        if (!(in.nu == in.nv && in.nu == in.slices))
            fail("the stack is not a cube of cells (" + std::to_string(in.nu) + " x " + std::to_string(in.nv) + " x " +
                 std::to_string(in.slices) + "); voids need one");
        const double du = (u1 - u0) / double(in.nu), dv = (v1 - v0) / double(in.nv), dw = (w1 - w0) / double(in.slices);
        if (std::fabs(du - dv) > 1e-9 * du || std::fabs(du - dw) > 1e-9 * du) fail("the stack's cells are not cubes");
        in.dim = 3;
        in.n = in.nu;
        in.bytes = 4;
        const int w = axis_index(in.stack_axis), u = (w + 1) % 3, v = (w + 2) % 3;
        in.frame.dim = 3;
        in.frame.n = in.n;
        in.frame.cell_mpc = du;
        in.frame.lo_mpc[size_t(w)] = w0;
        in.frame.lo_mpc[size_t(u)] = u0;
        in.frame.lo_mpc[size_t(v)] = v0;
        in.box_known = true;
        const double box = s.contains("box") ? num(s.at("box")) : 0.0;
        const bool whole = box > 0 && std::fabs(u0) < 1e-9 * box && std::fabs(v0) < 1e-9 * box && std::fabs(w0) < 1e-9 * box &&
                           std::fabs(u1 - box) < 1e-6 * box && std::fabs(v1 - box) < 1e-6 * box && std::fabs(w1 - box) < 1e-6 * box;
        in.frame.periodic = ov.periodic.value_or(whole);
        in.full_box_mpc = box > 0 ? box : du * double(in.n);
        in.stamp = stamp_of(in.density_path);
        const fs::path snapdir = fs::absolute(p).parent_path();
        if (snapdir.filename().generic_string().rfind("snapdir_", 0) == 0) {
            in.snap = snapdir.filename().generic_string().substr(8);
            in.sim = snapdir.parent_path().filename().generic_string();
        }
        if (const std::string c = first_combined(snapdir); !c.empty())
            if (const auto z = header_attr(c, "Redshift")) in.redshift = *z;
        in.method = s.contains("method") ? json::value_to<std::string>(s.at("method")) : "point";
        in.prefix = fs::path(in.root).filename().generic_string();
        return in;
    }
    // ---- a grid set: '<dir>/<prefix>' ----
    std::string root;
    if (fs::is_directory(p)) {                    // a snapshot folder: its PS-DTFE (else DTFE) grids
        fs::path ps = p / "ps_output", dt = p / "output";
        bool has_ps = !existing(ps.generic_string(), {"a_den", "den"}).empty();
        bool has_dt = !existing(dt.generic_string(), {"a_den", "den"}).empty();
        // no plain set: a sized one (ps_output1024.*, written with OUTPUT_PREFIX), the finest grid
        if (!has_ps)
            if (const std::string s = sized_grid_prefix(p.generic_string(), "ps_output"); !s.empty()) {
                ps = p / s;
                has_ps = true;
            }
        if (!has_dt)
            if (const std::string s = sized_grid_prefix(p.generic_string(), "output"); !s.empty()) {
                dt = p / s;
                has_dt = true;
            }
        if (ov.estimator == "ps" || (ov.estimator.empty() && has_ps)) root = ps.generic_string();
        else if (ov.estimator == "dtfe" || has_dt) root = dt.generic_string();
        else fail("no density grid (ps_output.a_den / output.a_den, or a sized set such as ps_output1024.a_den) in " +
                  p.generic_string());
    } else if (fs::is_regular_file(p)) {          // a grid file: its set
        const std::string s = p.generic_string();
        for (const char* suf : {".a_den", ".den"}) {
            const std::string x = suf;
            if (s.size() > x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0) root = s.substr(0, s.size() - x.size());
        }
        if (root.empty()) fail(s + " is not a density grid (.a_den or .den)");
    } else {
        root = p.generic_string();
        while (!root.empty() && root.back() == '.') root.pop_back();
    }
    in.kind = "grids";
    in.root = fs::absolute(root).lexically_normal().generic_string();
    in.density_path = in.field_path("density");
    if (in.density_path.empty()) fail("no density grid " + in.root + ".a_den (or .den)");
    const fs::path dir = fs::path(in.root).parent_path();
    const std::string prefix = fs::path(in.root).filename().generic_string();
    in.stamp = stamp_of(in.density_path);
    const uintmax_t size = fs::file_size(in.density_path);

    std::optional<json::value> side = read_json(in.root + ".gui.json");
    const json::object* so = side && side->is_object() ? &side->as_object() : nullptr;
    const std::optional<GridExtent> part = grid_extent(in.root);
    const char* const no_window = "a --grid-window output: its voids are not supported yet";
    if (part && part->window && !ov.region) fail(no_window);
    int dim = ov.dim.value_or(0);
    if (!dim && so && so->contains("dim")) dim = int(num(so->at("dim")));
    in.bytes = 0;
    for (int b : {4, 8}) {
        for (int d : (dim ? std::vector<int>{dim} : std::vector<int>{3, 2})) {
            const int64_t n = side_of(size, d, 1, b);
            if (n > 0 && !in.bytes) {
                in.n = n;
                in.dim = d;
                in.bytes = b;
            }
        }
    }
    if (!in.bytes) fail(in.density_path + ": " + std::to_string(size) + " bytes is not an n^3 or n^2 float32/float64 grid");

    // the box: an override, the run's sidecar, else the snapshot header beside the grids (TNG layout)
    std::vector<double> lohi;
    bool periodic = true;
    double header_box = 0.0;
    if (so) {
        const double unit = so->contains("mpc_unit") ? num(so->at("mpc_unit")) : 1.0;
        lohi = nums(so->if_contains("box_mpc"));
        if (lohi.size() != size_t(2 * in.dim)) {
            lohi.clear();
            for (double v : nums(so->if_contains("box"))) lohi.push_back(v / unit);
        }
        if (lohi.size() != size_t(2 * in.dim) && so->contains("input_file") && so->at("input_file").is_string()) {
            const auto b = header_attr(json::value_to<std::string>(so->at("input_file")), "BoxSize");
            lohi.clear();
            if (b && *b > 0)
                for (int a = 0; a < in.dim; a++) lohi.insert(lohi.end(), {0.0, *b / unit});
        }
        if (so->contains("input_file") && so->at("input_file").is_string()) {
            const std::string input = json::value_to<std::string>(so->at("input_file"));
            const auto b = header_attr(input, "BoxSize");
            if (b && *b > 0) header_box = *b / unit;
            if (const auto z = header_attr(input, "Redshift")) in.redshift = *z;
        }
        if (so->contains("periodic") && so->at("periodic").is_bool()) periodic = so->at("periodic").as_bool();
        if (so->contains("window") && !nums(so->if_contains("window")).empty())
            fail(no_window);
    }
    // what the program itself wrote down holds over the settings beside it, which may be an earlier run's; where the two
    // agree on the box it is the settings' (in double precision, the program's edges in single)
    double close = 0;
    if (part && part->box_mpc.size() == size_t(2 * in.dim)) {
        bool same = lohi.size() == part->box_mpc.size();
        for (const double v : part->box_mpc) close = std::max(close, 1e-6 * std::fabs(v));
        for (size_t i = 0; same && i < lohi.size(); i++) same = std::fabs(lohi[i] - part->box_mpc[i]) <= close;
        if (!same) lohi = part->box_mpc;
        periodic = part->periodic;
    }
    const std::string combined = first_combined(dir);
    if (!combined.empty() && !hdf5_readable(combined))
        fail(combined + ": the snapshot header file is not a readable HDF5 file");
    if (lohi.size() != size_t(2 * in.dim) && !combined.empty()) {
        const auto b = header_attr(combined, "BoxSize");
        if (b && *b > 0)
            for (int a = 0; a < in.dim; a++) lohi.insert(lohi.end(), {0.0, *b / 1000.0});
    }
    if (!combined.empty() && header_box <= 0) {
        const auto b = header_attr(combined, "BoxSize");
        if (b && *b > 0) header_box = *b / 1000.0;
    }
    if (!combined.empty()) {
        if (std::isnan(in.redshift))
            if (const auto z = header_attr(combined, "Redshift")) in.redshift = *z;
        // rho_bar = n m / V, h-free (FieldSet._read_meta)
        const auto box = header_attr(combined, "BoxSize");
        const auto np = header_attr(combined, "NumPart_ThisFile", 1);
        auto mass = header_attr(combined, "MassTable", 1);
        if (box && np && mass && *mass > 0) {
            double m = *mass;
            if (!header_has(combined, "HFreeUnits")) m /= h5::snapshot_value(h5::open_file(combined), "HubbleParam").value_or(1.);
            const double bm = *box / 1000.0;
            in.rho_bar = *np * m / (bm * bm * bm);
        }
    }
    if (const std::string dn = dir.filename().generic_string(); dn.rfind("snapdir_", 0) == 0) {
        in.snap = dn.substr(8);
        in.sim = dir.parent_path().filename().generic_string();
    }
    if (ov.region) lohi = *ov.region;
    else if (ov.box_mpc) {
        lohi.clear();
        for (int a = 0; a < in.dim; a++) lohi.insert(lohi.end(), {0.0, *ov.box_mpc});
    }
    if (ov.periodic) periodic = *ov.periodic;
    in.frame.dim = in.dim;
    in.frame.n = in.n;
    in.frame.periodic = periodic;
    if (lohi.size() == size_t(2 * in.dim)) {
        const double len0 = lohi[1] - lohi[0];
        for (int a = 0; a < in.dim; a++) {
            const double len = lohi[size_t(2 * a + 1)] - lohi[size_t(2 * a)];
            if (!(len > 0)) fail("the box is empty along an axis");
            if (std::fabs(len - len0) > 1e-9 * len0 + close) fail("the grid's cells are not cubes (the box is not a cube): voids need cubic cells");
            in.frame.lo_mpc[size_t(a)] = lohi[size_t(2 * a)];
        }
        in.frame.cell_mpc = len0 / double(in.n);
        in.box_known = true;
    } else {
        in.frame.cell_mpc = 1.0;      // no box anywhere: cell units
    }
    in.full_box_mpc = header_box > 0 ? header_box : in.frame.cell_mpc * double(in.n);
    in.method = prefix.rfind("ps_", 0) == 0 || (so && so->contains("estimator") && so->at("estimator").is_string() &&
                                               json::value_to<std::string>(so->at("estimator")) == "ps")
                    ? "ps" : "dtfe";
    in.prefix = (prefix == "ps_output" || prefix == "output") ? "" : prefix;
    return in;
}

Grid<float> read_density(const OutputInput& in, int k, bool copies) {
    if (k < 1 || in.n % k) fail("the grid (" + std::to_string(in.n) + " cells) does not divide into blocks of " + std::to_string(k));
    for (int f = k; copies && f > 1 && k % f == 0 && in.kind == "grids" && in.dim == 3; f /= 2)      // the smallest copy that does
        for (const auto& [suffix, path] : coarse_files(in.root, int(in.n / f)))
            if (coarse_mode(suffix) == "mean" && fs::path(in.root + "." + suffix) == fs::path(in.density_path)) {
                OutputInput c = in;
                c.density_path = path, c.n = c.frame.n = in.n / f, c.frame.cell_mpc *= f;
                Grid<float> g = read_density(c, k / f);
                keep_scale(in, *kept_scale(c));
                return g;
            }
    const int dim = in.dim;
    const int64_t m = in.n / k;
    const Cell dims{m, m, dim == 3 ? m : 1};
    if (in.kind == "stack") {
        PlaneFile f(in.density_path, 4, uint64_t(in.nv * in.nu));
        const int w = axis_index(in.stack_axis), u = (w + 1) % 3, v = (w + 2) % 3;
        return reduce_blocks(3, in.slices, in.nv, in.nu, k, Reduce::mean,
                             [&](int64_t s, std::vector<double>& out) { f.read(s, out); },
                             [&](int64_t s, int64_t j, int64_t i) {
                                 Cell c{0, 0, 0};
                                 c[size_t(w)] = s, c[size_t(v)] = j, c[size_t(u)] = i;
                                 return c;
                             },
                             dims);
    }
    const uint64_t plane = dim == 3 ? uint64_t(in.n * in.n) : uint64_t(in.n);
    PlaneFile f(in.density_path, in.bytes, plane);
    if (k == 1 && in.bytes == 4) {                   // as stored: one read
        Grid<float> g = read_whole(f, dim, in.n, [](float*, int64_t) {});
        double sum = 0.0;
        int64_t cnt = 0;
        for (int64_t i = 0; i < g.size(); i += kSample, cnt++) sum += double(g.v[size_t(i)]);
        const double by = keep_scale(in, density_scale(in, sum, cnt));
        if (by != 1.0) {                             // float32 / float32(rho_bar), as numpy's raw / rho_bar
            const float fby = float(by);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < g.size(); i++) g.v[size_t(i)] = g.v[size_t(i)] / fby + 0.0f;
        }
        return g;
    }
    // one pass over the file: rarely its values are to be divided by something, and it is read again
    Samples samples(in.n, plane);
    auto reduced = [&](double scale) {
        const float fscale = float(scale);
        return reduce_blocks(dim, in.n, dim == 3 ? in.n : 1, in.n, k, Reduce::mean,
                             [&](int64_t pl, std::vector<double>& out) {
                                 f.read(pl, out);
                                 samples.take(pl, out);
                                 if (scale != 1.0)     // float32 / float32(rho_bar), as numpy's raw / rho_bar
                                     for (auto& x : out) x = double(float(x) / fscale);
                             },
                             [&](int64_t pl, int64_t r, int64_t c) { return dim == 3 ? Cell{pl, r, c} : Cell{pl, c, 0}; },
                             dims);
    };
    Grid<float> g = reduced(1.0);
    const double scale = keep_scale(in, samples.scale(in));
    if (scale == 1.0) return g;
    g.release();
    return reduced(scale);
}

DensityPlanes::DensityPlanes(const OutputInput& in) : path_(in.density_path), bytes_(in.bytes), n_(in.n), rho_bar_(in.rho_bar) {
    if (in.kind != "grids" || in.dim != 3) fail(in.root + ": planes need a 3D grid set");
    fd_ = ::open(path_.c_str(), O_RDONLY);
    if (fd_ < 0) fail("cannot open " + path_);
    sum_.assign(size_t(n_), 0.0);
    std::vector<float> buf(size_t(n_ * n_));
    double sum = 0.0;
    int64_t cnt = 0;
    const int64_t some = std::min<int64_t>(8, n_), np = n_ * n_;
    for (int64_t t = 0; t < some; t++) {
        const int64_t pl = t * n_ / some;
        read(pl, buf.data());
        sum += sum_[size_t(pl)];
        cnt += ((pl + 1) * np + 996) / 997 - (pl * np + 996) / 997;
    }
    const double mean = cnt ? sum / double(cnt) : 1.0;
    // (neither from so few: 1 for now, settled() has them all)
    scale_ = rho_bar_ > 0 && !(mean > 0.2 && mean < 5.0) && mean / rho_bar_ > 0.2 && mean / rho_bar_ < 5.0 ? rho_bar_ : 1.0;
}

DensityPlanes::~DensityPlanes() {
    if (fd_ >= 0) ::close(fd_);
}

void DensityPlanes::read(int64_t plane, float* out) {
    const int64_t np = n_ * n_, first = plane * np;
    std::vector<double> wide(bytes_ == 8 ? size_t(np) : 0);
    char* dst = bytes_ == 8 ? reinterpret_cast<char*>(wide.data()) : reinterpret_cast<char*>(out);
    const int64_t size = np * bytes_;
    for (int64_t got = 0; got < size;) {
        const ssize_t r = ::pread(fd_, dst + got, size_t(std::min<int64_t>(size - got, int64_t(1) << 30)), off_t(first * bytes_ + got));
        if (r <= 0) fail("cannot read " + path_);
        got += r;
    }
    double s = 0.0;                                   // the samples, as stored
    for (int64_t q = (first + 996) / 997 * 997 - first; q < np; q += 997) s += bytes_ == 8 ? wide[size_t(q)] : double(out[q]);
    sum_[size_t(plane)] = s;
    if (bytes_ == 8)
        for (int64_t q = 0; q < np; q++) out[q] = float(wide[size_t(q)]);
    if (scale_ != 1.0) {
        const float f = float(scale_);
        for (int64_t q = 0; q < np; q++) out[q] = out[q] / f;
    }
}

bool DensityPlanes::settled() {
    double sum = 0.0;
    for (double s : sum_) sum += s;
    const double scale = scale_of_mean(sum / double((n_ * n_ * n_ + 996) / 997), rho_bar_);
    if (scale == scale_) return true;
    scale_ = scale;
    return false;
}

std::vector<float> read_density_slab(const OutputInput& in, int64_t i0, int64_t i1) {
    if (in.kind != "grids" || in.dim != 3 || i1 <= i0) fail(in.root + ": a slab needs a 3D grid set");
    const size_t plane = size_t(in.n * in.n);
    PlaneFile f(in.density_path, in.bytes, plane);
    const std::optional<double> kept = kept_scale(in);
    const double scale = (kept ? *kept : density_scale(in, f, plane)) * double(i1 - i0);
    std::vector<double> sum(plane, 0.0), buf;
    for (int64_t i = i0; i < i1; i++) {
        f.read(((i % in.n) + in.n) % in.n, buf);
        for (size_t c = 0; c < plane; c++) sum[c] += buf[c];
    }
    std::vector<float> out(plane);
    for (size_t c = 0; c < plane; c++) out[c] = float(sum[c] / scale);
    return out;
}

Grid<float> read_field(const OutputInput& in, const std::string& field, int k, const std::string& from) {
    const std::string path = from.empty() ? in.field_path(field) : from;
    if (path.empty()) return {};
    const int dim = in.dim;
    const int64_t m = in.n / k;
    const Cell dims{m, m, dim == 3 ? m : 1};
    const bool streams = field == "streams";
    if (in.kind == "stack") {
        PlaneFile f(path, streams ? 2 : 4, uint64_t(in.nv * in.nu));
        const int w = axis_index(in.stack_axis), u = (w + 1) % 3, v = (w + 2) % 3;
        Grid<float> g = reduce_blocks(3, in.slices, in.nv, in.nu, k, streams ? Reduce::any : Reduce::mean,
                                      [&](int64_t s, std::vector<double>& out) {
                                          f.read(s, out);
                                          if (streams)
                                              for (auto& x : out) x = std::fabs(x - 1.0) <= 1e-3 ? 0.0 : 1.0;
                                      },
                                      [&](int64_t s, int64_t j, int64_t i) {
                                          Cell c{0, 0, 0};
                                          c[size_t(w)] = s, c[size_t(v)] = j, c[size_t(u)] = i;
                                          return c;
                                      },
                                      dims);
        if (streams)
            for (auto& x : g.v) x = x != 0.0f ? 2.0f : 1.0f;
        return g;
    }
    const uintmax_t size = fs::file_size(path);
    const int bytes = side_of(size, dim, 1, 4) == in.n ? 4 : side_of(size, dim, 1, 8) == in.n ? 8 : 0;
    if (!bytes) fail(path + " does not match the density grid's size");
    const uint64_t plane = dim == 3 ? uint64_t(in.n * in.n) : uint64_t(in.n);
    PlaneFile f(path, bytes, plane);
    std::unique_ptr<PlaneFile> hidden;
    if (streams) {
        const std::string hp = in.field_path("hidden_streams");
        if (!hp.empty()) {
            const uintmax_t hs = fs::file_size(hp);
            const int hb = side_of(hs, dim, 1, 4) == in.n ? 4 : side_of(hs, dim, 1, 8) == in.n ? 8 : 0;
            if (hb) hidden = std::make_unique<PlaneFile>(hp, hb, plane);
        }
    }
    if (k == 1 && bytes == 4 && (!hidden || hidden->bytes == 4)) {      // (as below, a part of the file at a time)
        if (!streams)                                                   // (+ 0: a sum from 0 has no -0)
            return read_whole(f, dim, in.n, [](float* v, int64_t count) {
                for (int64_t i = 0; i < count; i++) v[i] = v[i] + 0.0f;
            });
        Grid<float> g = read_whole(f, dim, in.n, [](float* v, int64_t count) {
            for (int64_t i = 0; i < count; i++) v[i] = std::fabs(v[i] - 1.0f) <= 1e-3f ? 1.0f : 2.0f;
        });
        if (hidden) {
            constexpr int64_t kPart = int64_t(1) << 21;
            each((g.size() + kPart - 1) / kPart, [&](int64_t p) {
                thread_local std::vector<float> h;
                h.resize(size_t(std::min(kPart, g.size() - p * kPart)));
                if (!hidden->read_bytes(uint64_t(p * kPart) * 4, h.data(), h.size() * 4)) fail("cannot read " + hidden->path);
                float* const v = g.v.data() + p * kPart;
                for (size_t i = 0; i < h.size(); i++) v[i] = (int(std::nearbyint(h[i])) & 1) ? 2.0f : v[i];
            });
        }
        return g;
    }
    Grid<float> g = reduce_blocks(dim, in.n, dim == 3 ? in.n : 1, in.n, k, streams ? Reduce::any : Reduce::mean,
                                  [&](int64_t pl, std::vector<double>& out) {
                                      f.read(pl, out);
                                      if (!streams) return;
                                      thread_local std::vector<double> hbuf;
                                      if (hidden) hidden->read(pl, hbuf);
                                      for (size_t i = 0; i < out.size(); i++) {
                                          // io.single_stream_mask: |s - 1| <= 1e-3 in float32, bit 1 of hidden clear
                                          bool single = std::fabs(float(out[i]) - 1.0f) <= 1e-3f;
                                          if (hidden) single = single && ((int(std::nearbyint(float(hbuf[i]))) & 1) == 0);
                                          out[i] = single ? 0.0 : 1.0;
                                      }
                                  },
                                  [&](int64_t pl, int64_t r, int64_t c) { return dim == 3 ? Cell{pl, r, c} : Cell{pl, c, 0}; },
                                  dims);
    if (streams)
        for (auto& x : g.v) x = x != 0.0f ? 2.0f : 1.0f;      // as a stream count: 1 single, 2 multi
    return g;
}

VecGrid read_velocity(const OutputInput& in, int k) {
    VecGrid out;
    const std::string path = in.kind == "stack" ? std::string() : in.field_path("velocity");
    if (path.empty() || in.dim != 3) return out;
    if (k < 1 || in.n % k) fail("the grid (" + std::to_string(in.n) + " cells) does not divide into blocks of " + std::to_string(k));
    if (!std::isfinite(in.redshift)) fail(path + ": no redshift in the snapshot header for its km/s");
    const uintmax_t size = fs::file_size(path);
    const int bytes = side_of(size, 3, 3, 4) == in.n ? 4 : side_of(size, 3, 3, 8) == in.n ? 8 : 0;
    if (!bytes) fail(path + " does not match the density grid's size");
    // FieldSet.scale_factor32: float32(a^0.5); a float32 grid is scaled in float32, a float64 one in double
    const float fac = float(std::pow(1.0 / (1.0 + in.redshift), 0.5));
    const int64_t n = in.n, m = n / k;
    out.n = m;
    large_zeros(out.v, m * m * m * 3);
    PlaneFile f(path, bytes, uint64_t(n * n * 3));
    if (k == 1 && bytes == 4) {
        read_into(f, out.v, [fac](float* v, int64_t count) {
            for (int64_t i = 0; i < count; i++) v[i] = v[i] * fac + 0.0f;
        });
        return out;
    }
    const double inv = 1.0 / double(k * k * k);
    each(m, [&](int64_t p) {
        thread_local std::vector<double> buf, acc;
        acc.assign(size_t(m * m * 3), 0.0);
        for (int64_t q = 0; q < k; q++) {
            f.read(p * k + q, buf);
            const double* raw = buf.data();
            for (int64_t r = 0; r < n; r++) {
                double* to = &acc[size_t((r / k) * m * 3)];
                for (int64_t c = 0; c < m; c++, to += 3)
                    for (int64_t t = 0; t < k; t++, raw += 3)
                        for (int a = 0; a < 3; a++) to[a] += bytes == 4 ? double(float(raw[a]) * fac) : raw[a] * double(fac);
            }
        }
        for (size_t i = 0; i < acc.size(); i++) out.v[size_t(p * m * m * 3) + i] = float(k == 1 ? acc[i] : acc[i] * inv);
    });
    return out;
}

Grid<float> read_single_fraction(const OutputInput& in, int k) {
    const std::string path = in.field_path("streams");
    if (path.empty()) return {};
    const int dim = in.dim;
    const int64_t m = in.n / k;
    const Cell dims{m, m, dim == 3 ? m : 1};
    // 1 for a single-stream cell, 0 otherwise; a block's mean is its single-stream fraction
    auto single = [](double s, const double* hidden) {
        bool one = std::fabs(float(s) - 1.0f) <= 1e-3f;
        if (hidden) one = one && ((int(std::nearbyint(float(*hidden))) & 1) == 0);
        return one ? 1.0 : 0.0;
    };
    if (in.kind == "stack") {
        PlaneFile f(path, 2, uint64_t(in.nv * in.nu));
        const int w = axis_index(in.stack_axis), u = (w + 1) % 3, v = (w + 2) % 3;
        return reduce_blocks(3, in.slices, in.nv, in.nu, k, Reduce::mean,
                             [&](int64_t s, std::vector<double>& out) {
                                 f.read(s, out);
                                 for (auto& x : out) x = single(x, nullptr);
                             },
                             [&](int64_t s, int64_t j, int64_t i) {
                                 Cell c{0, 0, 0};
                                 c[size_t(w)] = s, c[size_t(v)] = j, c[size_t(u)] = i;
                                 return c;
                             },
                             dims);
    }
    const uintmax_t size = fs::file_size(path);
    const int bytes = side_of(size, dim, 1, 4) == in.n ? 4 : side_of(size, dim, 1, 8) == in.n ? 8 : 0;
    if (!bytes) fail(path + " does not match the density grid's size");
    const uint64_t plane = dim == 3 ? uint64_t(in.n * in.n) : uint64_t(in.n);
    PlaneFile f(path, bytes, plane);
    std::unique_ptr<PlaneFile> hidden;
    if (const std::string hp = in.field_path("hidden_streams"); !hp.empty()) {
        const uintmax_t hs = fs::file_size(hp);
        const int hb = side_of(hs, dim, 1, 4) == in.n ? 4 : side_of(hs, dim, 1, 8) == in.n ? 8 : 0;
        if (hb) hidden = std::make_unique<PlaneFile>(hp, hb, plane);
    }
    if (k == 1 && bytes == 4 && !hidden)
        return read_whole(f, dim, in.n, [](float* v, int64_t count) {
            for (int64_t i = 0; i < count; i++) v[i] = std::fabs(v[i] - 1.0f) <= 1e-3f ? 1.0f : 0.0f;
        });
    return reduce_blocks(dim, in.n, dim == 3 ? in.n : 1, in.n, k, Reduce::mean,
                         [&](int64_t pl, std::vector<double>& out) {
                             thread_local std::vector<double> hbuf;
                             f.read(pl, out);
                             if (hidden) hidden->read(pl, hbuf);
                             for (size_t i = 0; i < out.size(); i++) out[i] = single(out[i], hidden ? &hbuf[i] : nullptr);
                         },
                         [&](int64_t pl, int64_t r, int64_t c) { return dim == 3 ? Cell{pl, r, c} : Cell{pl, c, 0}; },
                         dims);
}

Grid<float> read_stream_count(const OutputInput& in, int k) {
    const std::string path = in.kind == "stack" ? std::string() : in.field_path("streams");
    if (path.empty()) return {};
    const int dim = in.dim;
    const int64_t m = in.n / k;
    const uintmax_t size = fs::file_size(path);
    const int bytes = side_of(size, dim, 1, 4) == in.n ? 4 : side_of(size, dim, 1, 8) == in.n ? 8 : 0;
    if (!bytes) fail(path + " does not match the density grid's size");
    PlaneFile f(path, bytes, dim == 3 ? uint64_t(in.n * in.n) : uint64_t(in.n));
    if (k == 1 && bytes == 4)
        return read_whole(f, dim, in.n, [](float* v, int64_t count) {
            for (int64_t i = 0; i < count; i++) v[i] = v[i] + 0.0f;
        });
    return reduce_blocks(dim, in.n, dim == 3 ? in.n : 1, in.n, k, Reduce::mean,
                         [&](int64_t pl, std::vector<double>& out) { f.read(pl, out); },
                         [&](int64_t pl, int64_t r, int64_t c) { return dim == 3 ? Cell{pl, r, c} : Cell{pl, c, 0}; },
                         {m, m, dim == 3 ? m : 1});
}

}  // namespace lamina
