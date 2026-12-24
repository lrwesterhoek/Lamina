// lamina pointmaps: the maps of point-evaluated planes and slice stacks, ready to draw (plot_PS_DTFE's and
// plot_pointeval's '--sample-points' maps, plot_pointeval_panels, plot_pointeval_stack; dtfelib.io.PointPlane and
// dtfelib.pointstack did this in numpy before, and those scripts now only draw).
//   plane: an output's '<root>.pts_*' files with their 'lamina plane' sidecar: per field the central plane (or the
//          mean over the planes, --project slab), KxK sub-samples averaged per pixel (a bitmask OR-ed; --panels: the
//          stream count's largest), the derived fields (|v|, sigma_3D, |sigma^2_ij|, divergence, shear, vorticity,
//          |grad rho|) in km/s units, and Gaussian-smoothed copies (scipy's, periodic), each (nv, nu);
//   stack: a 'lamina stack' folder: slices, the plane across the slices at a fraction of u or v, or the mean over a
//          range of slices (the caustic mask OR-ed, the dispersion over the slab's mass).
// One HDF5 table.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

#include "cli.h"
#include "fieldset.h"
#include "grid.h"
#include "ndfilter.h"
#include "pointstack.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

namespace po = boost::program_options;
namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }

// dtfelib.io.PointPlane._PTS_FIELDS: field -> (file extension, components, u-unit exponent; < 0: none)
struct PtsField {
    const char* name;
    const char* ext;
    int comps;
    double exp;
};
const PtsField kPts[] = {
    {"density", ".pts_den", 1, -1}, {"streams", ".pts_streams", 1, -1}, {"velocity", ".pts_vel", 3, 0.5},
    {"dispersion", ".pts_velDisp", 6, 1.0}, {"velGrad", ".pts_velGrad", 9, 0.5}, {"denGrad", ".pts_denGrad", 3, -1},
    {"caustic", ".pts_caustic", 1, -1},
};
// dtfelib.pointeval.STYLES: the maps drawn, in their order
const char* const kStyles[] = {"density", "streams", "speed", "dispTrace", "dispMag", "velDiv", "velShear", "velVort",
                               "denGradMag"};
const char* const kDerivative[] = {"velDiv", "velShear", "velVort", "denGradMag"};   // pointeval.DERIVATIVE_FIELDS

const PtsField* pts(const std::string& n) {
    for (const auto& f : kPts)
        if (n == f.name) return &f;
    return nullptr;
}

std::string base_of(const std::string& name) {
    if (name == "speed") return "velocity";
    if (name == "dispTrace" || name == "dispMag") return "dispersion";
    if (name == "velDiv" || name == "velShear" || name == "velVort") return "velGrad";
    if (name == "denGradMag") return "denGrad";
    return name;
}

struct Plane {
    std::string prefix, sidecar;
    json::object side;
    int64_t nu = 0, nv = 0, planes = 0, k = 1;
    double redshift = 0;
    bool slab = false, panels = false;

    bool available(const std::string& base) const { return fs::is_regular_file(prefix + pts(base)->ext); }

    // one stored field as PointPlane._load: (nv, nu[, comps]) doubles
    std::vector<double> load(const std::string& name) const {
        const PtsField* f = pts(name);
        const bool ints = name == "streams" || name == "caustic";
        const int64_t c = f->comps, rows = nv * k, cols = nu * k, per = rows * cols * c;
        const std::string path = prefix + f->ext;
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + path);
        auto plane_at = [&](int64_t p, std::vector<double>& out) {
            out.resize(size_t(per));
            in.seekg(std::streamoff(p * per * (ints ? 4 : 8)));
            if (ints) {
                std::vector<int32_t> buf(static_cast<size_t>(per));
                in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size() * 4));
                for (size_t q = 0; q < buf.size(); q++) out[q] = double(buf[q]);
            } else {
                in.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size() * 8));
            }
            if (!in) throw std::runtime_error(path + ": shorter than its sidecar says");
        };
        std::vector<double> arr, one;
        std::vector<int64_t> bits;
        const bool bitmask = name == "caustic";
        // the panels' stream count is the central plane's, whatever the density's projection
        if (slab && !(panels && name == "streams")) {
            // the mean over the planes, summed plane by plane (numpy's reduction over the leading axis); a bitmask OR-ed
            for (int64_t p = 0; p < planes; p++) {
                plane_at(p, one);
                if (bitmask) {
                    if (bits.empty()) bits.assign(one.size(), 0);
                    for (size_t q = 0; q < one.size(); q++) bits[q] |= int64_t(one[q]);
                } else if (p == 0) {
                    arr = one;
                } else {
                    for (size_t q = 0; q < one.size(); q++) arr[q] += one[q];
                }
            }
            if (bitmask) {
                arr.resize(bits.size());
                for (size_t q = 0; q < bits.size(); q++) arr[q] = double(bits[q]);
            } else {
                for (auto& x : arr) x /= double(planes);
            }
        } else {
            plane_at(planes / 2, arr);
        }
        if (k > 1) {
            // each KxK block: averaged (a bitmask OR-ed; --panels: the stream count's largest)
            std::vector<double> out(size_t(nv * nu * c));
            const bool largest = panels && name == "streams";
            for (int64_t j = 0; j < nv; j++)
                for (int64_t i = 0; i < nu; i++)
                    for (int64_t cc = 0; cc < c; cc++) {
                        double acc = 0;
                        int64_t bm = 0;
                        bool first = true;
                        for (int64_t a = 0; a < k; a++)
                            for (int64_t b = 0; b < k; b++) {
                                const double x = arr[size_t(((j * k + a) * cols + (i * k + b)) * c + cc)];
                                if (bitmask) bm |= int64_t(x);
                                else if (largest) acc = first ? x : std::max(acc, x);
                                else acc += x;
                                first = false;
                            }
                        out[size_t((j * nu + i) * c + cc)] = bitmask ? double(bm) : largest ? acc : acc / double(k * k);
                    }
            arr.swap(out);
        }
        if (f->exp >= 0) {
            const double s = std::pow(1.0 / (1.0 + redshift), f->exp);
            if (s != 1.0)
                for (auto& x : arr) x *= s;
        }
        return arr;
    }

    // PointPlane.field: a stored field (its first component) or a derived one, (nv, nu), from the stored field it is made
    // of (load(base_of(name))); a field of one component is that array itself, moved out
    std::vector<double> field(const std::string& name, std::vector<double>& stored) const {
        const size_t n = size_t(nv * nu);
        if (pts(name) && pts(name)->comps == 1) return std::move(stored);
        std::vector<double> out(n);
        const std::vector<double>&v = stored, &d = stored, &g9 = stored;
        if (name == "speed" || name == "denGradMag") {
            for (size_t q = 0; q < n; q++) {
                const double* p = &v[q * 3];
                out[q] = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
            }
        } else if (name == "dispTrace" || name == "dispMag") {
            for (size_t q = 0; q < n; q++) {
                const double* p = &d[q * 6];                                // xx xy xz yy yz zz
                out[q] = name == "dispTrace" ? std::sqrt(std::max(p[0] + p[3] + p[5], 0.0))
                                             : std::sqrt(p[0] * p[0] + p[3] * p[3] + p[5] * p[5] +
                                                         2 * (p[1] * p[1] + p[2] * p[2] + p[4] * p[4]));
            }
        } else if (name == "velDiv" || name == "velShear" || name == "velVort") {
            for (size_t q = 0; q < n; q++) {
                const double* g = &g9[q * 9];                               // [d*3+j] = dv_j/dx_d
                auto G = [&](int a, int b) { return g[a * 3 + b]; };
                if (name == "velDiv") {
                    out[q] = G(0, 0) + G(1, 1) + G(2, 2);
                } else if (name == "velVort") {
                    const double wx = G(1, 2) - G(2, 1), wy = G(2, 0) - G(0, 2), wz = G(0, 1) - G(1, 0);
                    out[q] = std::sqrt(wx * wx + wy * wy + wz * wz);
                } else {
                    const double div3 = (G(0, 0) + G(1, 1) + G(2, 2)) / 3.0;
                    double s = 0;
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            double e = 0.5 * (G(a, b) + G(b, a));
                            if (a == b) e -= div3;
                            s += e * e;
                        }
                    out[q] = std::sqrt(s);
                }
            }
        } else {
            throw std::runtime_error("unknown point field '" + name + "'");
        }
        return out;
    }
};

double num(const json::object& o, const char* key, double dflt = 0) {
    auto it = o.find(key);
    return it == o.end() || !it->value().is_number() ? dflt : json_num(it->value());
}
std::string str(const json::object& o, const char* key, const std::string& dflt = "") {
    auto it = o.find(key);
    return it == o.end() || !it->value().is_string() ? dflt : json_str(it->value());
}

// PointPlane's geometry check: the '.pts_den' file holds planes x (nv K) x (nu K) doubles
bool plane_fits(Plane& p, const std::string& sidecar) {
    const auto v = read_json_file(sidecar);
    if (!v || !v->is_object()) return false;
    p.side = v->as_object();
    p.nu = int64_t(num(p.side, "nu"));
    p.nv = int64_t(num(p.side, "nv"));
    p.planes = int64_t(num(p.side, "planes"));
    p.k = int64_t(num(p.side, "supersample", 1));
    std::error_code ec;
    const auto size = fs::file_size(p.prefix + ".pts_den", ec);
    if (ec) return false;
    p.sidecar = sidecar;
    return int64_t(size / 8) == p.planes * p.nv * p.k * p.nu * p.k;
}

// the slice's file was made again after these values
bool out_of_date(const Plane& p) {
    std::error_code e1, e2;
    const auto slice = fs::last_write_time(fs::path(p.sidecar).replace_extension(".bin"), e1), values = fs::last_write_time(p.prefix + ".pts_den", e2);
    return !e1 && !e2 && slice > values;
}

void write_plane(TableWriter& t, Plane& p, std::vector<std::string> fields, double smooth, double dsmooth, bool info) {
    std::vector<std::string> avail;
    for (const char* n : kStyles)
        if (p.available(base_of(n))) avail.push_back(n);
    if (p.available("caustic")) avail.push_back("caustic");
    t.attr_strings("available", avail);
    for (const auto& n : avail) t.attr("src_" + n, p.prefix + pts(base_of(n))->ext);
    std::vector<std::string> todo;
    for (const auto& n : avail)
        if (fields.empty() ? n != "caustic" : std::find(fields.begin(), fields.end(), n) != fields.end()) todo.push_back(n);
    t.attr_strings("fields", todo);
    if (info) return;
    std::vector<double> stored;                 // the stored field the next maps are made of, read once for all of them
    for (size_t m = 0; m < todo.size(); m++) {
        const std::string &n = todo[m], base = base_of(n);
        if (m == 0 || base_of(todo[m - 1]) != base) stored = p.load(base);
        const std::vector<double> data = p.field(n, stored);
        if (m + 1 == todo.size() || base_of(todo[m + 1]) != base) std::vector<double>().swap(stored);
        auto smoothed = [&](double sigma) {
            Grid<double> g(2, p.nv, p.nu, 1);
            g.v = data;
            gaussian_filter(g, sigma, Edge::wrap);
            return g.v;
        };
        t.f64(n, smooth > 0 ? smoothed(smooth) : data, {hsize_t(p.nv), hsize_t(p.nu)});
        const bool deriv = std::find(std::begin(kDerivative), std::end(kDerivative), n) != std::end(kDerivative);
        if (deriv && dsmooth > 0 && smooth == 0) t.f64(n + "_smooth", smoothed(dsmooth), {hsize_t(p.nv), hsize_t(p.nu)});
        if (n == "density") {
            double lo = INFINITY, hi = -INFINITY, sum = 0;
            for (double x : data) lo = std::min(lo, x), hi = std::max(hi, x), sum += x;
            t.attr("density_min", lo);
            t.attr("density_max", hi);
            t.attr("density_mean", sum / double(data.size()));
        }
        if (n == "streams") {
            double hi = -INFINITY;
            int64_t multi = 0;
            for (double x : data) hi = std::max(hi, x), multi += x > 1;
            t.attr("streams_max", hi);
            t.attr("multi_stream_fraction", double(multi) / double(data.size()));
        }
    }
}

// pointstack.py's reads, as the stack script prepares them: float32 values, 'speed' from the velocity (float32), the
// caustic mask as the fold flag (both parity bits)
std::vector<float> stack_slice(const PointStack& st, const std::string& name, int64_t k) {
    if (name == "speed") {
        const auto v = st.slice("velocity", k);
        std::vector<float> out(v.size() / 3);
        for (size_t q = 0; q < out.size(); q++) {
            const float* p = &v[q * 3];
            out[q] = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        }
        return out;
    }
    return st.slice(name, k);
}

std::vector<float> fold_flag(std::vector<float> v) {
    for (auto& x : v) x = (int32_t(x) & 3) == 3 ? 1.0f : 0.0f;
    return v;
}

// PointStack.project: the mean over the written slices k0..k1-1 (float64 sums), the caustic mask OR-ed, the dispersion
// over the slab's mass
std::vector<float> stack_project(const PointStack& st, const std::string& name, const std::vector<int64_t>& ks) {
    const size_t n = size_t(st.nv * st.nu);
    if (name == "caustic") {
        std::vector<uint32_t> acc(n, 0);
        for (int64_t k : ks) {
            const auto s = st.slice(name, k);
            for (size_t q = 0; q < n; q++) acc[q] |= uint32_t(s[q]);
        }
        return std::vector<float>(acc.begin(), acc.end());
    }
    if (name == "dispTrace") {
        const bool has_den = st.has("density"), has_vel = st.has("velocity") && has_den;
        std::vector<double> m(n, 0), plain(n, 0), w(n, 0), big_v;
        if (has_vel) {
            std::vector<double> p(n * 3, 0);
            for (int64_t k : ks) {
                const auto rho = st.slice("density", k), v = st.slice("velocity", k);
                for (size_t q = 0; q < n; q++) {
                    m[q] += double(rho[q]);
                    for (int c = 0; c < 3; c++) p[q * 3 + size_t(c)] += double(rho[q]) * double(v[q * 3 + size_t(c)]);
                }
            }
            big_v.assign(n * 3, 0.0);
            for (size_t q = 0; q < n; q++)
                if (m[q] > 0)
                    for (int c = 0; c < 3; c++) big_v[q * 3 + size_t(c)] = p[q * 3 + size_t(c)] / m[q];
            std::fill(m.begin(), m.end(), 0.0);
        }
        for (int64_t k : ks) {
            const auto sd = st.slice("dispTrace", k);
            std::vector<float> rho, v;
            if (has_den) rho = st.slice("density", k);
            if (has_vel) v = st.slice("velocity", k);
            for (size_t q = 0; q < n; q++) {
                double s2 = double(sd[q]) * double(sd[q]);
                plain[q] += s2;
                if (has_den) {
                    const double r = double(rho[q]);
                    m[q] += r;
                    if (has_vel) {
                        double dd = 0;
                        for (int c = 0; c < 3; c++) {
                            const double dv = double(v[q * 3 + size_t(c)]) - big_v[q * 3 + size_t(c)];
                            dd += dv * dv;
                        }
                        s2 = s2 + dd;
                    }
                    w[q] += r * s2;
                }
            }
        }
        std::vector<float> out(n);
        for (size_t q = 0; q < n; q++) {
            const double o = has_den && m[q] > 0 ? w[q] / m[q] : plain[q] / double(ks.size());
            out[q] = float(std::sqrt(std::max(o, 0.0)));
        }
        return out;
    }
    std::vector<double> acc;
    for (int64_t k : ks) {
        const auto s = stack_slice(st, name, k);
        if (acc.empty()) acc.assign(s.begin(), s.end());
        else
            for (size_t q = 0; q < s.size(); q++) acc[q] += double(s[q]);
    }
    std::vector<float> out(acc.size());
    for (size_t q = 0; q < acc.size(); q++) out[q] = float(acc[q] / double(ks.size()));
    return out;
}

}  // namespace

int run_pointmaps(int argc, char** argv) {
    std::string mode, path, out, estimator = "auto", prefix, plane_json, project = "plane", cut;
    std::vector<std::string> fields;
    std::vector<int64_t> slices, proj;
    double smooth = 0, dsmooth = 10.0, at = NAN;
    bool info = false, panels = false;
    po::options_description opts(
        "lamina pointmaps plane <snapshot dir | output root> -o <table.h5> [options]\n"
        "lamina pointmaps stack <stack folder> -o <table.h5> (--slice K.. | --at W | --cut u=F|v=F | --mean K0 K1)\n\n"
        "Maps of point values ready to draw: a '--sample-points' plane's fields, or a stack's slices, cuts across them and "
        "means.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("fields", po::value(&fields)->multitoken(), "the maps (default: every available one)")
        ("estimator", po::value(&estimator), "plane, a snapshot folder: ps, dtfe or auto (default: the folder's .pts_den)")
        ("prefix", po::value(&prefix), "plane, a snapshot folder: the outputs' prefix")
        ("plane", po::value(&plane_json), "plane: the sidecar (.json) of 'lamina plane' (default: found beside the snapshot "
                                          "folders)")
        ("project", po::value(&project), "plane: plane (default, the central one) or slab (the mean of all)")
        ("smooth", po::value(&smooth), "plane: a Gaussian smoothing of every map, sigma in pixels (default 0)")
        ("derivative-smooth", po::value(&dsmooth), "plane: sigma in pixels of the smoothed gradient maps (default 10; 0: none)")
        ("panels", po::bool_switch(&panels), "plane: the stream count's largest sub-sample per pixel (plot_pointeval_panels)")
        ("info", po::bool_switch(&info), "the geometry and the available maps only")
        ("slice", po::value(&slices)->multitoken(), "stack: these slices")
        ("at", po::value(&at), "stack: the slice nearest this position along the axis")
        ("cut", po::value(&cut), "stack: a plane across the slices, u=F or v=F (F from 0 to 1)")
        ("mean", po::value(&proj)->multitoken(), "stack: the mean of slices K0..K1-1 (the slab's average)");
    po::options_description hidden;
    hidden.add_options()("mode", po::value(&mode))("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("mode", 1).add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("pointmaps", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help") || mode.empty()) {
        std::cout << opts << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    if (path.empty() || out.empty()) return say("lamina pointmaps: give the input and -o <table.h5> ('lamina pointmaps --help')"), 2;
    try {
        if (mode == "plane") {
            if (project != "plane" && project != "slab") return say("lamina pointmaps: --project must be plane or slab"), 2;
            Plane p;
            p.slab = project == "slab";
            p.panels = panels;
            std::string snapdir;
            if (fs::is_directory(path)) {
                snapdir = path;
                std::string pre = prefix;
                if (pre.empty()) {
                    if (estimator == "ps") pre = "ps_output";
                    else if (estimator == "dtfe") pre = "output";
                    else pre = fs::is_regular_file(fs::path(path) / "ps_output.pts_den") ? "ps_output" : "output";
                }
                while (!pre.empty() && pre.back() == '.') pre.pop_back();
                p.prefix = (fs::path(path) / pre).generic_string();
            } else {
                p.prefix = path;
                snapdir = fs::path(path).parent_path().generic_string();
            }
            if (!fs::is_regular_file(p.prefix + ".pts_den"))
                throw std::runtime_error("no point-evaluated plane: " + p.prefix + ".pts_den does not exist");
            // the sidecar: given, else the first under the snapshot folders' parent whose geometry fits
            bool ok = false;
            if (!plane_json.empty()) {
                ok = plane_fits(p, plane_json);
                if (!ok) throw std::runtime_error(plane_json + ": not this run's plane (" + p.prefix + ".pts_den holds another number of points)");
            } else {
                std::vector<std::string> cands;
                for (const char* stem : {"pointeval_plane_", "hires_plane_"}) {
                    std::vector<std::string> these;
                    std::error_code ec;
                    for (const auto& e : fs::directory_iterator(fs::path(snapdir).parent_path(), ec)) {
                        const std::string nm = e.path().filename().generic_string();
                        if (nm.rfind(stem, 0) == 0 && e.path().extension() == ".json") these.push_back(e.path().generic_string());
                    }
                    std::sort(these.begin(), these.end());
                    cands.insert(cands.end(), these.begin(), these.end());
                }
                for (const auto& c : cands)
                    if ((ok = plane_fits(p, c)) && !out_of_date(p)) break;
                if (!ok)
                    throw std::runtime_error(p.prefix + ".pts_den exists but no matching *_plane_*.json in " +
                                             fs::path(snapdir).parent_path().generic_string());
            }
            if (out_of_date(p))
                throw std::runtime_error("the point values are older than the slice: run this snapshot again with the slice " + p.sidecar);
            // the redshift: this snapshot's header, else the sidecar's (the plane file is shared across snapshots)
            const std::string comb = first_combined_in(snapdir);
            bool from_header = false;
            if (!comb.empty()) {
                try {
                    p.redshift = read_snapshot_meta(comb).redshift;
                    from_header = true;
                } catch (const std::exception&) {
                }
            }
            if (!from_header) p.redshift = num(p.side, "redshift", 0.0);
            TableWriter t(out);
            write_plane(t, p, fields, smooth, dsmooth, info);
            t.attr("format", "lamina-pointmaps-1");
            t.attr("mode", "plane");
            t.attr("prefix", p.prefix);
            t.attr("plane", p.sidecar);
            t.attr("nu", p.nu);
            t.attr("nv", p.nv);
            t.attr("planes", p.planes);
            t.attr("supersample", p.k);
            t.attr("project", project);
            t.attr("axis", str(p.side, "axis", "z"));
            t.attr("u_axis", str(p.side, "u_axis", "x"));
            t.attr("v_axis", str(p.side, "v_axis", "y"));
            t.attr("redshift", p.redshift);
            t.attr("redshift_from_header", int64_t(from_header));
            t.attr("smooth", smooth);
            t.attr("derivative_smooth", dsmooth);
            for (const char* key : {"center", "thickness", "rho_bar_1e10"})
                if (p.side.contains(key) && p.side.at(key).is_number()) t.attr(key, num(p.side, key));
            t.f64("extent", {num(p.side, "u0"), num(p.side, "u1"), num(p.side, "v0"), num(p.side, "v1")});
            t.close();
            return 0;
        }
        if (mode != "stack") return say("lamina pointmaps: the mode is plane or stack"), 2;
        const PointStack st(path);
        std::vector<std::string> names = fields;
        if (names.empty())
            for (const auto& f : st.fields)
                if (f != "velocity") names.push_back(f);
        if (st.has("velocity") && fields.empty()) names.push_back("speed");
        for (const auto& n : names)
            if (!st.has(n)) throw std::runtime_error("not in this stack: " + n);
        const std::vector<uint8_t> done = st.done();
        TableWriter t(out);
        const json::object& s = st.side;
        if (info) {
        } else if (!proj.empty()) {
            if (proj.size() != 2 || !(0 <= proj[0] && proj[0] < proj[1] && proj[1] <= st.slices))
                throw std::runtime_error("--mean needs 0 <= K0 < K1 <= " + std::to_string(st.slices));
            std::vector<int64_t> ks;
            for (int64_t k = proj[0]; k < proj[1]; k++)
                if (done[size_t(k)]) ks.push_back(k);
            if (ks.empty()) throw std::runtime_error("no written slice in " + std::to_string(proj[0]) + ".." + std::to_string(proj[1] - 1));
            for (const auto& n : names) {
                auto m = stack_project(st, n, ks);
                if (n == "caustic") m = fold_flag(m);
                t.f32(n, m, {hsize_t(st.nv), hsize_t(st.nu)});
            }
            t.attr("k0", proj[0]);
            t.attr("k1", proj[1]);
            t.attr("n_written", int64_t(ks.size()));
        } else if (!cut.empty()) {
            const auto eq = cut.find('=');
            const std::string key = cut.substr(0, eq);
            const double frac = eq == std::string::npos ? NAN : std::stod(cut.substr(eq + 1));
            if ((key != "u" && key != "v") || !std::isfinite(frac)) throw std::runtime_error("--cut takes u=F or v=F, F a fraction 0..1");
            const int64_t nn = key == "v" ? st.nv : st.nu;
            const int64_t idx = std::min(nn - 1, std::max<int64_t>(0, int64_t(frac * double(nn))));
            for (const auto& n : names) {
                const std::string base = n == "speed" ? "velocity" : n;
                std::vector<float> m = key == "v" ? st.row(base, idx) : st.column(base, idx);
                if (n == "speed") {
                    std::vector<float> sp(m.size() / 3);
                    for (size_t q = 0; q < sp.size(); q++)
                        sp[q] = std::sqrt(m[q * 3] * m[q * 3] + m[q * 3 + 1] * m[q * 3 + 1] + m[q * 3 + 2] * m[q * 3 + 2]);
                    m.swap(sp);
                }
                if (n == "caustic") m = fold_flag(m);
                t.f32(n, m, {hsize_t(st.slices), hsize_t(key == "v" ? st.nu : st.nv)});
            }
            t.attr("cut", key);
            t.attr("cut_index", idx);
            t.attr("cut_position", key == "v" ? num(s, "v0") + frac * (num(s, "v1") - num(s, "v0"))
                                              : num(s, "u0") + frac * (num(s, "u1") - num(s, "u0")));
        } else {
            std::vector<int64_t> ks = slices;
            if (std::isfinite(at)) ks = {st.index_of(at)};
            if (ks.empty()) ks = {st.slices / 2};
            for (int64_t k : ks) {
                if (k < 0 || k >= st.slices) throw std::runtime_error("slice " + std::to_string(k) + " is outside 0.." + std::to_string(st.slices - 1));
                if (!done[size_t(k)]) throw std::runtime_error("slice " + std::to_string(k) + " is not written yet");
                for (const auto& n : names) {
                    auto m = stack_slice(st, n, k);
                    if (n == "caustic") m = fold_flag(m);
                    t.f32(n + "_" + std::to_string(k), m, {hsize_t(st.nv), hsize_t(st.nu)});
                }
            }
            t.i64("slices", ks);
        }
        std::vector<int64_t> d(done.begin(), done.end());
        int64_t written = 0;
        for (auto x : d) written += x;
        t.attr("format", "lamina-pointmaps-1");
        t.attr("mode", "stack");
        t.attr_strings("fields", names);
        t.attr_strings("stored", st.fields);
        t.attr("n_slices", st.slices);
        t.attr("n_done", written);
        t.attr("nu", st.nu);
        t.attr("nv", st.nv);
        t.attr("axis", st.axis);
        t.attr("method", st.method);
        t.attr("describe", st.describe());
        t.attr("side_json", py_json_dumps(json::value(st.side)));
        t.f64("coords", st.coords);
        t.u8("done", done);
        t.close();
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina pointmaps: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
