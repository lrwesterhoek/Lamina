// lamina plane: the sample points of a high-resolution slab image, the '--sample-points' input of a point-evaluation
// run (PS-DTFE).
//
// Writes the pixel centres of an nu x nv image, on '--planes' planes across a slab of '--thickness' centred at
// '--center' along '--axis', as the raw float64 N x 3 binary that '--sample-points' auto-detects ('<stem>.bin'), and
// a JSON sidecar of the geometry ('<stem>.json'). Coordinates are in the binary's box system (header lengths divided
// by '--mpc-unit').
//
// Planes sit at the midpoints of P equal layers of the slab, w_i = centre + thickness ((i + 1/2)/P - 1/2), so their
// mean is the midpoint-rule average over exactly the slab ("plane_rule": "midpoint" in the sidecar). The Python tool
// this replaces put the first and last plane on the slab's faces (numpy linspace), which averages over P/(P-1) of the
// thickness; a sidecar without "plane_rule" is such a plane. Its geometry still counts as the same for '--same-as', so
// an existing plane and its slices stay in use.
//
//     lamina plane --sim TNG100-3-Dark --snap 99 --axis z --center 55 --thickness 3 --planes 4 --nu 8192 -o plane
//     lamina plane --same-as plane.json --planes 4 --thickness 3      # exit 0: same, 3: differs or unreadable
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include <hdf5.h>

#include "cli.h"
#include "fieldset.h"
#include "numpy_ops.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

constexpr int kSameAsDiffers = 3;   // --same-as: the geometry differs (1/2 = the tool itself failed)

struct Header {
    double box = 0, redshift = 0;
    std::optional<double> rho_bar;   // 1e10 Msun / Mpc^3, h-free; none when the header lacks the mass
};

// Box size (box units), redshift and rho_bar, as FieldSet reads them.
Header read_header(const std::string& combined, double mpc_unit) {
    Header out;
    const auto box = h5_attr(combined, "Header", "BoxSize");
    if (!box || box->empty()) throw std::runtime_error(combined + ": no Header/BoxSize");
    out.box = (*box)[0] / mpc_unit;
    const auto z = h5_attr(combined, "Header", "Redshift");
    out.redshift = (z && !z->empty()) ? (*z)[0] : 0.0;
    const auto np = h5_attr(combined, "Header", "NumPart_ThisFile");
    const auto mt = h5_attr(combined, "Header", "MassTable");
    if (!np || np->size() < 2 || !mt || mt->size() < 2) return out;
    const int64_t npart = int64_t((*np)[1]);
    double mass = (*mt)[1];
    if (mass <= 0) {
        H5Quiet q;
        bool got = false;
        const hid_t f = H5Fopen(combined.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (f >= 0) {
            const hid_t d = H5Dopen2(f, "PartType1/Masses", H5P_DEFAULT);
            if (d >= 0) {
                const hid_t sp = H5Dget_space(d);
                hsize_t dims[1] = {0};
                if (H5Sget_simple_extent_ndims(sp) == 1 && H5Sget_simple_extent_dims(sp, dims, nullptr) == 1 &&
                    dims[0] > 0) {
                    hsize_t one = 1, zero = 0;
                    H5Sselect_hyperslab(sp, H5S_SELECT_SET, &zero, nullptr, &one, nullptr);
                    const hid_t ms = H5Screate_simple(1, &one, nullptr);
                    got = H5Dread(d, H5T_NATIVE_DOUBLE, ms, sp, H5P_DEFAULT, &mass) >= 0;
                    H5Sclose(ms);
                }
                H5Sclose(sp);
                H5Dclose(d);
            }
            H5Fclose(f);
        }
        if (!got) return out;
    }
    if (!h5_attr_exists(combined, "Header", "HFreeUnits")) {   // pre-unification files: 1e10 Msun/h
        const auto h = h5_attr(combined, "Header", "HubbleParam");
        if (!h || h->empty()) return out;
        mass /= (*h)[0];
    }
    if (npart > 0 && mass > 0) out.rho_bar = double(npart) * mass / std::pow(out.box, 3.0);
    return out;
}

// float(x) / int(x) of a sidecar value as Python takes them: numbers, and text that reads as one; nullopt otherwise.
std::optional<double> py_number(const json::value& v) {
    if (v.is_double()) return v.as_double();
    if (v.is_int64()) return double(v.as_int64());
    if (v.is_uint64()) return double(v.as_uint64());
    if (v.is_bool()) return v.as_bool() ? 1.0 : 0.0;
    if (v.is_string()) {
        const std::string s(v.as_string());
        char* end = nullptr;
        const double d = std::strtod(s.c_str(), &end);
        if (end == s.c_str()) return std::nullopt;
        while (*end == ' ' || *end == '\t' || *end == '\n') end++;
        if (*end) return std::nullopt;
        return d;
    }
    return std::nullopt;
}
std::optional<int64_t> py_int(const json::value& v) {
    if (v.is_string()) {   // int('4') works, int('4.0') does not
        const std::string s(v.as_string());
        char* end = nullptr;
        const long long i = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str()) return std::nullopt;
        while (*end == ' ' || *end == '\t' || *end == '\n') end++;
        if (*end) return std::nullopt;
        return int64_t(i);
    }
    const auto d = py_number(v);
    if (!d || !std::isfinite(*d)) return std::nullopt;
    return int64_t(std::trunc(*d));
}

}  // namespace

// Does an image-plane sidecar describe this geometry (dtfelib.io.plane_geometry_matches)? The centre counts only when
// one is given; a sidecar without 'supersample' means K = 1; the window is (u0, u1, v0, v1) in box units.
bool plane_geometry_matches(const json::value& side_v, std::optional<double> center, int64_t planes, double thickness,
                            int64_t supersample, const std::optional<std::vector<double>>& window) {
    if (!side_v.is_object()) return false;
    const auto& side = side_v.as_object();
    auto get = [&](const char* k) -> const json::value* {
        auto it = side.find(k);
        return it == side.end() ? nullptr : &it->value();
    };
    const json::value* bv = get("box");
    if (!bv) return false;
    const auto box = py_number(*bv);
    if (!box) return false;
    if (center) {
        const json::value* cv = get("center");
        if (!cv) return false;
        const auto c = py_number(*cv);
        if (!c || !(std::fabs(*c - *center) <= 1e-9)) return false;
    }
    auto int_or = [&](const char* k, int64_t d) -> std::optional<int64_t> {
        const json::value* v = get(k);
        return v ? py_int(*v) : std::optional<int64_t>(d);
    };
    const auto p = int_or("planes", 1), k = int_or("supersample", 1);
    if (!p || !k) return false;
    if (*p != planes || *k != supersample) return false;
    if (planes > 1) {
        const json::value* tv = get("thickness");
        const auto t = tv ? py_number(*tv) : std::optional<double>(0.0);
        if (!t || !(std::fabs(*t - thickness) <= 1e-9)) return false;
    }
    const double defaults[4] = {0.0, *box, 0.0, *box};
    const char* keys[4] = {"u0", "u1", "v0", "v1"};
    for (int i = 0; i < 4; i++) {
        const double want = window ? (*window)[size_t(i)] : defaults[i];
        const json::value* hv = get(keys[i]);
        const auto have = hv ? py_number(*hv) : std::optional<double>(defaults[i]);
        if (!have) return false;
        if (!(std::fabs(*have - want) <= 1e-9 * std::max(1.0, std::fabs(want)))) return false;
    }
    return true;
}

namespace {

std::string thousands(int64_t n) {
    std::string s = std::to_string(n), out;
    const int lead = int(s.size()) % 3;
    for (size_t i = 0; i < s.size(); i++) {
        if (i && (int(i) - lead) % 3 == 0) out += ',';
        out += s[i];
    }
    return out;
}

struct PlaneArgs {
    double mpc_unit = 1000.0, thickness = 2.0;
    std::optional<double> center;
    int64_t planes = 1, nu = 4096, supersample = 1;
    std::optional<std::vector<double>> window;
};

void write_plane(const std::string& combined, const Header& meta, char axis, const PlaneArgs& a,
                 const std::string& stem) {
    const int w_axis = axis - 'x';
    const int u_axis = (w_axis + 1) % 3, v_axis = (w_axis + 2) % 3;   // cyclic: z -> (x, y)
    const double box = meta.box;
    const double u0 = a.window ? (*a.window)[0] : 0.0, u1 = a.window ? (*a.window)[1] : box;
    const double v0 = a.window ? (*a.window)[2] : 0.0, v1 = a.window ? (*a.window)[3] : box;
    const double center = a.center ? *a.center : 0.5 * box;
    if (!(u1 > u0 && v1 > v0)) throw std::invalid_argument("empty image extent (u1<=u0 or v1<=v0)");

    const int64_t k = a.supersample;
    const int64_t nv = std::max<int64_t>(2, py_round_int(double(a.nu) * (v1 - v0) / (u1 - u0)));   // square pixels
    // K x K sub-sample centres per output pixel: offsets (i + 1/2)/K within the pixel, so the mean over the block is
    // the midpoint-rule estimate of the pixel-area average
    const int64_t fu = a.nu * k, fv = nv * k;
    std::vector<double> u(size_t(fu), 0.0), v(size_t(fv), 0.0), w(size_t(a.planes), 0.0);
    for (int64_t i = 0; i < fu; i++) u[size_t(i)] = u0 + ((double(i) + 0.5) * (u1 - u0)) / double(fu);
    for (int64_t j = 0; j < fv; j++) v[size_t(j)] = v0 + ((double(j) + 0.5) * (v1 - v0)) / double(fv);
    for (int64_t p = 0; p < a.planes; p++) {
        const double wp = a.planes == 1 ? center
                                        : center + a.thickness * ((double(p) + 0.5) / double(a.planes) - 0.5);
        w[size_t(p)] = np_mod(wp, box);   // periodic box
    }

    const std::string bin = stem + ".bin";
    FILE* f = std::fopen(bin.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + bin);
    std::vector<double> row(size_t(fu) * 3);
    for (int64_t p = 0; p < a.planes; p++)
        for (int64_t j = 0; j < fv; j++) {
            for (int64_t i = 0; i < fu; i++) {
                double* q = row.data() + size_t(i) * 3;
                q[u_axis] = u[size_t(i)];
                q[v_axis] = v[size_t(j)];
                q[w_axis] = w[size_t(p)];
            }
            if (std::fwrite(row.data(), sizeof(double), row.size(), f) != row.size()) {
                std::fclose(f);
                throw std::runtime_error("cannot write " + bin + " (disk full?)");
            }
        }
    if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + bin);

    const std::string axes = "xyz";
    json::object side;
    side["combined"] = combined;
    side["mpc_unit"] = a.mpc_unit;
    side["box"] = box;
    side["redshift"] = meta.redshift;
    side["rho_bar_1e10"] = meta.rho_bar ? json::value(*meta.rho_bar) : json::value(nullptr);
    side["axis"] = std::string(1, axis);
    side["u_axis"] = std::string(1, axes[size_t(u_axis)]);
    side["v_axis"] = std::string(1, axes[size_t(v_axis)]);
    side["u0"] = u0;
    side["u1"] = u1;
    side["v0"] = v0;
    side["v1"] = v1;
    side["nu"] = a.nu;
    side["nv"] = nv;
    side["supersample"] = k;
    side["center"] = center;
    side["thickness"] = a.thickness;
    side["planes"] = a.planes;
    side["plane_rule"] = "midpoint";
    json::array pc;
    for (double x : w) pc.emplace_back(x);
    side["plane_coords"] = std::move(pc);
    write_text(stem + ".json", py_json_dumps(side, 2));

    const int64_t n = a.planes * fv * fu;
    char gb[32];
    std::snprintf(gb, sizeof gb, "%.2f", double(n) * 24.0 / 1e9);
    std::cout << "wrote " << bin << ": " << thousands(n) << " points (" << gb << " GB) = " << a.nu << " x " << nv
              << " pixels" << (k > 1 ? " x " + std::to_string(k) + "x" + std::to_string(k) + " sub-samples" : "")
              << " x " << a.planes << " planes  [axis " << axis << " -> " << axes[size_t(u_axis)]
              << axes[size_t(v_axis)] << " image]" << std::endl;
}

}  // namespace

int run_plane(int argc, char** argv) {
    std::string sim, combined, axis = "z", axes_arg, out, same_as;
    std::optional<int> snap;
    PlaneArgs a;
    po::options_description opts(
        "lamina plane (--sim NAME --snap N | --combined FILE) -o STEM [options]\n"
        "lamina plane --same-as SIDECAR.json [geometry options]\n\n"
        "The sample points of a slab image for a point-evaluation run ('--sample-points'): the pixel centres of an "
        "nu x nv image on --planes planes across a slab of --thickness centred at --center along --axis, as float64 "
        "N x 3 ('<stem>.bin'), plus the geometry ('<stem>.json'). Planes sit at the midpoints of equal layers of the "
        "slab. Coordinates are in the binary's box system (header lengths / --mpc-unit).\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("sim", po::value(&sim), "simulation name (under LAMINA_DATA_ROOT); needs --snap")
        ("snap", po::value<int>(), "snapshot number (with --sim)")
        ("combined", po::value(&combined), "explicit combined_*.hdf5 snapshot path")
        ("mpc-unit", po::value(&a.mpc_unit), "input length units per box unit, the binary's --mpc-unit (default 1000)")
        ("axis", po::value(&axis), "projection axis x, y or z (default z: the image is x-y)")
        ("axes", po::value(&axes_arg),
         "one plane file per axis, e.g. 'xyz' or 'x,y,z' -> <stem>_x.bin/.json etc. (overrides --axis); each axis is "
         "a separate point-evaluation run")
        ("center", po::value<double>(), "slab centre along the axis (default box/2)")
        ("thickness", po::value(&a.thickness), "slab thickness, only used with --planes > 1 (default 2 box units)")
        ("planes", po::value(&a.planes),
         "sampling planes across the slab (default 1 = a single crisp cross-section). For a smooth projected look use "
         ">= 16 with the plot's --project slab; a handful of planes ghosts every inclined structure")
        ("nu", po::value(&a.nu), "pixels along the horizontal image axis (default 4096)")
        ("supersample", po::value(&a.supersample),
         "K: evaluate K x K sub-samples per output pixel and average them (default 1 = the pixel centre); K > 1 "
         "estimates the pixel-area average, as the deposit grid reports. Costs K^2 sample points")
        ("plane-window", po::value<std::vector<double>>()->multitoken(),
         "U0 U1 V0 V1: the image's extent in box units (default the whole box); the pipeline's PLANE_WINDOW")
        ("out,o", po::value(&out), "output stem: writes <stem>.bin + <stem>.json")
        ("same-as", po::value(&same_as),
         "write nothing: compare the requested geometry (--center/--planes/--thickness/--supersample/--plane-window; "
         "the centre only when given) with an existing plane's sidecar; exit 0 when it is the same, 3 when it differs "
         "or cannot be read (other statuses: the tool failed, e.g. invalid input)");
    po::options_description all;
    all.add(opts);
    po::positional_options_description pos;
    po::variables_map vm;
    if (!cli_parse("plane", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (vm.count("snap")) snap = vm["snap"].as<int>();
    if (vm.count("center")) a.center = vm["center"].as<double>();
    if (vm.count("plane-window")) {
        a.window = vm["plane-window"].as<std::vector<double>>();
        if (a.window->size() != 4) {
            std::cerr << "lamina plane: error: --plane-window takes 4 numbers: U0 U1 V0 V1" << std::endl;
            return 2;
        }
    }
    if (!sim.empty() && !combined.empty()) {
        std::cerr << "lamina plane: error: --sim and --combined exclude each other" << std::endl;
        return 2;
    }
    if (axis != "x" && axis != "y" && axis != "z") {
        std::cerr << "lamina plane: error: --axis must be x, y or z (got '" << axis << "')" << std::endl;
        return 2;
    }
    if (a.supersample < 1) {
        std::cerr << "--supersample must be >= 1" << std::endl;
        return 1;
    }
    if (a.thickness <= 0 || a.planes < 1 || a.nu < 2) {
        std::cerr << "non-positive thickness, or degenerate planes/nu" << std::endl;
        return 1;
    }
    if (a.window) {
        const auto& wv = *a.window;
        if (wv[1] <= wv[0] || wv[3] <= wv[2] || std::min(wv[0], wv[2]) < 0) {
            std::cerr << "empty image extent (u1<=u0 or v1<=v0) or a negative start" << std::endl;
            return 1;
        }
    }
    if (!same_as.empty()) {
        std::optional<json::value> side;
        std::string why;
        if (!fs::is_regular_file(same_as)) why = "no such file";
        else {
            side = read_json_file(same_as);
            if (!side) why = "not JSON";
        }
        if (!side) {
            std::cout << "differs: cannot read " << same_as << " (" << why << ")" << std::endl;
            return kSameAsDiffers;
        }
        const bool same = plane_geometry_matches(*side, a.center, a.planes, a.thickness, a.supersample, a.window);
        std::cout << (same ? "same" : "differs") << std::endl;
        return same ? 0 : kSameAsDiffers;
    }
    try {
        // LAMINA_SIM names the simulation only when neither --sim nor --combined is given
        if (sim.empty() && combined.empty()) sim = require_sim("");
    } catch (const std::exception& e) {
        std::cerr << "lamina plane: error: one of --sim / --combined is required; " << e.what() << std::endl;
        return 2;
    }
    if (out.empty()) {
        std::cerr << "lamina plane: error: -o/--out is required" << std::endl;
        return 2;
    }
    try {
        std::string snapshot;
        if (!sim.empty()) {
            if (!snap) {
                std::cerr << "lamina plane: error: --sim needs --snap" << std::endl;
                return 2;
            }
            char b[40];
            std::snprintf(b, sizeof b, "combined_%03d.hdf5", *snap);
            snapshot = py_path(snapdir_path(sim, *snap) + "/" + b);
        } else {
            snapshot = py_path(combined);
        }
        if (!fs::is_regular_file(snapshot)) {
            std::cerr << "snapshot not found: " << snapshot << std::endl;
            return 1;
        }
        const Header meta = read_header(snapshot, a.mpc_unit);
        std::vector<char> axes;
        if (!axes_arg.empty()) {
            std::string bad;
            for (char c : axes_arg) {
                if (c == ',' || std::isspace(static_cast<unsigned char>(c))) continue;
                if (c != 'x' && c != 'y' && c != 'z') bad += std::string(bad.empty() ? "" : ", ") + "'" + c + "'";
                else axes.push_back(c);
            }
            if (!bad.empty()) {
                std::cerr << "--axes: unknown axis/axes [" << bad << "]; use letters from x,y,z" << std::endl;
                return 1;
            }
        } else {
            axes.push_back(axis[0]);
        }
        for (char ax : axes) {
            // <stem>_x when several axes, plain <stem> for a single one
            const std::string stem = py_path(axes.size() == 1 ? out : out + "_" + std::string(1, ax));
            write_plane(snapshot, meta, ax, a, stem);
        }
    } catch (const std::exception& e) {
        std::cerr << "lamina plane: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace lamina
