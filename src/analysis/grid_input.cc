#include "grid_input.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include "../posix_compat.h"

#include <boost/json.hpp>
#include <hdf5.h>

#include "fieldset.h"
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

void read_at(FILE* f, uint64_t offset, void* dst, size_t bytes, const std::string& path) {
    if (fseeko(f, off_t(offset), SEEK_SET) != 0 || fread(dst, 1, bytes, f) != bytes) fail("cannot read " + path);
}

// One file read plane by plane (planes along its slowest axis), values as double.
struct PlaneFile {
    std::string path;
    FILE* f = nullptr;
    int bytes = 4;                    // 4: float32, 8: float64, 2: uint16
    uint64_t plane_values = 0;
    std::vector<unsigned char> raw;
    PlaneFile(const std::string& p, int b, uint64_t pv) : path(p), bytes(b), plane_values(pv) {
        f = std::fopen(p.c_str(), "rb");
        if (!f) fail("cannot open " + p);
        raw.resize(size_t(pv) * size_t(b));
    }
    ~PlaneFile() {
        if (f) std::fclose(f);
    }
    void read(int64_t plane, std::vector<double>& out) {
        read_at(f, uint64_t(plane) * plane_values * uint64_t(bytes), raw.data(), raw.size(), path);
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

enum class Reduce { mean, any };   // any: a block is 1 where any of its cells is non-zero

// Averages (or ORs) k^dim blocks of a grid whose planes (along axis 0 of the stored layout) come from 'plane', into a
// grid of the output's frame; 'place' maps (plane, row, col) of the coarse stored layout to the output's (x, y, z).
Grid<float> reduce_blocks(int dim, int64_t planes, int64_t rows, int64_t cols, int k, Reduce op,
                          const std::function<void(int64_t, std::vector<double>&)>& plane,
                          const std::function<Cell(int64_t, int64_t, int64_t)>& place, const Cell& out_dims) {
    const int64_t mp = planes / k, mr = dim == 3 ? rows / k : 1, mc = cols / k;
    Grid<float> out(dim, out_dims[0], out_dims[1], out_dims[2]);
    std::vector<double> acc(size_t(mr * mc)), buf;
    const double inv = 1.0 / std::pow(double(k), dim);
    for (int64_t p = 0; p < mp; p++) {
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int64_t q = 0; q < k; q++) {
            plane(p * k + q, buf);
            for (int64_t r = 0; r < mr * (dim == 3 ? k : 1); r++)
                for (int64_t c = 0; c < mc * k; c++) {
                    const double v = buf[size_t(r * cols + c)];
                    double& a = acc[size_t((dim == 3 ? r / k : 0) * mc + c / k)];
                    if (op == Reduce::mean) a += v;
                    else if (v != 0.0) a = 1.0;
                }
        }
        for (int64_t r = 0; r < mr; r++)
            for (int64_t c = 0; c < mc; c++) {
                const double a = acc[size_t(r * mc + c)];
                const Cell x = place(p, r, c);
                out(x[0], x[1], x[2]) = float(op == Reduce::mean ? (k == 1 ? a : a * inv) : a);
            }
    }
    return out;
}

const json::object* stack_sidecar(const fs::path& dir, json::value& keep) {
    auto v = read_json(dir / "stack.json");
    if (!v || !v->is_object()) fail((dir / "stack.json").generic_string() + " cannot be read");
    keep = *v;
    return &keep.as_object();
}

int axis_index(const std::string& a) { return a == "x" ? 0 : a == "y" ? 1 : 2; }

// the convention: rho/rho_bar (mean ~1) or physical (mean ~rho_bar), from every 997th value as FieldSet does. Returns
// what the stored values are divided by.
double density_scale(const OutputInput& in, PlaneFile& f, uint64_t plane) {
    double sum = 0.0;
    int64_t cnt = 0;
    std::vector<double> buf;
    const int64_t total = in.n * int64_t(plane);
    int64_t next = 0;
    for (int64_t pl = 0; pl < in.n && next < total; pl++) {
        const int64_t lo = pl * int64_t(plane), hi = lo + int64_t(plane);
        if (next >= hi) continue;
        f.read(pl, buf);
        for (; next < hi; next += 997) {
            sum += buf[size_t(next - lo)];
            cnt++;
        }
    }
    const double mean = cnt ? sum / double(cnt) : 1.0;
    if (mean > 0.2 && mean < 5.0) return 1.0;
    if (in.rho_bar > 0 && mean / in.rho_bar > 0.2 && mean / in.rho_bar < 5.0) return in.rho_bar;
    fail("the density grid's mean " + std::to_string(mean) + " is neither rho/rho_bar (~1) nor a known rho_bar");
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
    return "";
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
            fail("a --grid-window output: its voids are not supported yet");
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
        const auto h = header_attr(combined, "HubbleParam");
        if (box && np && mass && *mass > 0) {
            double m = *mass;
            if (!header_has(combined, "HFreeUnits") && h) m /= *h;
            const double bm = *box / 1000.0;
            in.rho_bar = *np * m / (bm * bm * bm);
        }
        const std::string dn = dir.filename().generic_string();
        if (dn.rfind("snapdir_", 0) == 0) {
            in.snap = dn.substr(8);
            in.sim = dir.parent_path().filename().generic_string();
        }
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
            if (std::fabs(len - len0) > 1e-9 * len0) fail("the grid's cells are not cubes (the box is not a cube): voids need cubic cells");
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

Grid<float> read_density(const OutputInput& in, int k) {
    if (k < 1 || in.n % k) fail("the grid (" + std::to_string(in.n) + " cells) does not divide into blocks of " + std::to_string(k));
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
    const double scale = density_scale(in, f, plane);
    if (k == 1 && in.bytes == 4 && scale == 1.0) {   // as stored: one read
        Grid<float> g(dim, in.n, in.n, dim == 3 ? in.n : 1);
        FILE* fp = std::fopen(in.density_path.c_str(), "rb");
        if (!fp) fail("cannot open " + in.density_path);
        const size_t got = std::fread(g.v.data(), 4, g.v.size(), fp);
        std::fclose(fp);
        if (got != g.v.size()) fail("cannot read " + in.density_path);
        return g;
    }
    const float fscale = float(scale);
    return reduce_blocks(dim, in.n, dim == 3 ? in.n : 1, in.n, k, Reduce::mean,
                         [&](int64_t pl, std::vector<double>& out) {
                             f.read(pl, out);
                             if (scale != 1.0)     // float32 / float32(rho_bar), as numpy's raw / rho_bar
                                 for (auto& x : out) x = double(float(x) / fscale);
                         },
                         [&](int64_t pl, int64_t r, int64_t c) { return dim == 3 ? Cell{pl, r, c} : Cell{pl, c, 0}; },
                         dims);
}

std::vector<float> read_density_slab(const OutputInput& in, int64_t i0, int64_t i1) {
    if (in.kind != "grids" || in.dim != 3 || i1 <= i0) fail(in.root + ": a slab needs a 3D grid set");
    const size_t plane = size_t(in.n * in.n);
    PlaneFile f(in.density_path, in.bytes, plane);
    const double scale = density_scale(in, f, plane) * double(i1 - i0);
    std::vector<double> sum(plane, 0.0), buf;
    for (int64_t i = i0; i < i1; i++) {
        f.read(((i % in.n) + in.n) % in.n, buf);
        for (size_t c = 0; c < plane; c++) sum[c] += buf[c];
    }
    std::vector<float> out(plane);
    for (size_t c = 0; c < plane; c++) out[c] = float(sum[c] / scale);
    return out;
}

Grid<float> read_field(const OutputInput& in, const std::string& field, int k) {
    const std::string path = in.field_path(field);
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
    std::vector<double> hbuf;
    Grid<float> g = reduce_blocks(dim, in.n, dim == 3 ? in.n : 1, in.n, k, streams ? Reduce::any : Reduce::mean,
                                  [&](int64_t pl, std::vector<double>& out) {
                                      f.read(pl, out);
                                      if (!streams) return;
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
    out.v.assign(size_t(m * m * m * 3), 0.0f);
    PlaneFile f(path, bytes, uint64_t(n * n * 3));
    std::vector<double> buf, acc(size_t(m * m * 3));
    const double inv = 1.0 / double(k * k * k);
    for (int64_t p = 0; p < m; p++) {
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int64_t q = 0; q < k; q++) {
            f.read(p * k + q, buf);
            for (int64_t r = 0; r < n; r++)
                for (int64_t c = 0; c < n; c++)
                    for (int a = 0; a < 3; a++) {
                        const double raw = buf[size_t((r * n + c) * 3 + a)];
                        const double v = bytes == 4 ? double(float(raw) * fac) : raw * double(fac);
                        acc[size_t(((r / k) * m + c / k) * 3 + a)] += v;
                    }
        }
        for (size_t i = 0; i < acc.size(); i++) out.v[size_t(p * m * m * 3) + i] = float(k == 1 ? acc[i] : acc[i] * inv);
    }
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
    std::vector<double> hbuf;
    return reduce_blocks(dim, in.n, dim == 3 ? in.n : 1, in.n, k, Reduce::mean,
                         [&](int64_t pl, std::vector<double>& out) {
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
    return reduce_blocks(dim, in.n, dim == 3 ? in.n : 1, in.n, k, Reduce::mean,
                         [&](int64_t pl, std::vector<double>& out) { f.read(pl, out); },
                         [&](int64_t pl, int64_t r, int64_t c) { return dim == 3 ? Cell{pl, r, c} : Cell{pl, c, 0}; },
                         {m, m, dim == 3 ? m : 1});
}

}  // namespace lamina
