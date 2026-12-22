// The launcher's Custom job (see jobs.h): runspec_custom.py's CustomSpec, the program itself on the user's own snapshot
// file, and the snapshot-file probes it uses.
#include "../posix_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>

#include <hdf5.h>

#include "../gadget_binary.h"
#include "h5util.h"
#include "jobs.h"
#include "jobs_detail.h"
#include "launcher_text.h"
#include "proc.h"
#include "util.h"

namespace lamina::jobs {

using namespace detail;
using runlog::py_space;
using runlog::py_strip;

namespace {

std::string parent_of(const std::string& p) {      // str(Path(p).parent)
    const std::string n = py_path(p);
    const auto k = n.rfind('/');
    if (k == std::string::npos) return ".";
    if (k == 0) return "/";
    return n.substr(0, k);
}
std::string stem_of(const std::string& p) {        // Path(p).stem
    const std::string n = name_of(p);
    const auto k = n.rfind('.');
    if (k == std::string::npos || k == 0 || k + 1 == n.size()) return n;
    return n.substr(0, k);
}
std::string joined(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (size_t k = 0; k < v.size(); k++) out += (k ? sep : "") + v[k];
    return out;
}
std::string option_name(const std::string& t) { return t.substr(0, t.find('=')); }   // t.split('=', 1)[0]

// shlex.split's ValueError words for a line whose quotes or escape do not close
std::string shlex_error(const std::string& s) {
    if (runlog::shlex_split(s + "x")) return "No escaped character";
    if (!s.empty() && s.back() == '\\' && runlog::shlex_split(s + "x\"") && !runlog::shlex_split(s + "\""))
        return "No escaped character";
    return "No closing quotation";
}

h5::Id open_quiet(const std::string& path) {
    h5::quiet();
    return h5::Id(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
}

// the root's link names in name order (h5py's keys())
std::vector<std::string> root_names(hid_t f) {
    std::vector<std::string> out;
    H5G_info_t gi;
    if (H5Gget_info(f, &gi) < 0) return out;
    for (hsize_t i = 0; i < gi.nlinks; i++) {
        const ssize_t len = H5Lget_name_by_idx(f, ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT);
        if (len < 0) continue;
        std::string n(size_t(len) + 1, '\0');
        H5Lget_name_by_idx(f, ".", H5_INDEX_NAME, H5_ITER_INC, i, n.data(), n.size(), H5P_DEFAULT);
        n.resize(size_t(len));
        out.push_back(n);
    }
    return out;
}

H5I_type_t kind_of(hid_t loc, const std::string& name) {
    const hid_t o = H5Oopen(loc, name.c_str(), H5P_DEFAULT);
    if (o < 0) return H5I_BADID;
    const H5I_type_t t = H5Iget_type(o);
    H5Oclose(o);
    return t;
}

// 'path in group' as h5py answers it: every link along the path exists
bool has_path(hid_t loc, const std::string& path) {
    if (path.empty()) return false;
    std::string sofar;
    size_t i = path[0] == '/' ? 1 : 0;
    if (i) sofar = "/";
    while (i <= path.size()) {
        size_t j = path.find('/', i);
        if (j == std::string::npos) j = path.size();
        if (j > i) {
            sofar += (sofar.empty() || sofar == "/" ? "" : "/") + path.substr(i, j - i);
            if (H5Lexists(loc, sofar.c_str(), H5P_DEFAULT) <= 0) return false;
            if (j < path.size() && kind_of(loc, sofar) != H5I_GROUP) return false;
        }
        i = j + 1;
    }
    return true;
}

// float(attrs[name]) of /Header: one value, else nullopt (as Python's float() of a longer array raises)
std::optional<double> header_attr_read(const std::string& path, const char* name) {
    try {
        const h5::Id f = open_quiet(path);
        if (!f.ok() || !has_path(f, "Header")) return std::nullopt;
        if (const auto s = h5::swift_header_value(f, name)) return s;     // (SWIFT's BoxSize is a 3-vector)
        const h5::Id g(H5Oopen(f, "Header", H5P_DEFAULT));
        if (!g.ok() || !h5::has_attr(g, name)) return std::nullopt;
        const auto v = h5::attr_doubles(g, name);
        if (v.size() != 1) return std::nullopt;
        return v[0];
    } catch (const std::exception&) {
        return std::nullopt;
    }
}
std::optional<double> header_attr(const std::string& path, const char* name) {
    return remembered_value(path, std::string("header-one:") + name, [&] { return header_attr_read(path, name); });
}

}  // namespace

// ------------------------------------------------------------------------------------------------ probes
std::string custom_out_default() { return py_path(runlog::expand_user("~") + "/DTFE-output"); }

CustomSpec demo_spec(const std::string& output_dir) {
    const std::string od = output_dir.empty() ? custom_out_default() + "/demo" : py_path(runlog::expand_user(output_dir));
    CustomSpec d;
    d.input_file = od + "/crossed_waves_32.hdf5";
    d.input_type = 105;
    d.mpc_unit = 1.0;
    d.periodic = true;
    d.estimator_ = "ps";
    d.lagrangian = "file";
    d.grid = 64;
    d.fields = {"density_a", "velocity_a", "dispersion_a", "divergence_a"};
    d.vertex_mass = false;
    d.caustics = true;
    d.output_dir = od;
    d.output_name = "demo";
    d.demo_n = 32;
    d.demo_file = od + "/crossed_waves_32.hdf5";
    d.normalise();
    return d;
}

std::optional<int> snapshot_dim(const std::string& path, int64_t input_type) {
    const std::string p = expanded(path);
    if (!is_file(p)) return std::nullopt;
    if (input_type == 105) {
        try {
            const h5::Id f = open_quiet(p);
            if (!f.ok()) return std::nullopt;
            auto names = root_names(f);
            std::sort(names.begin(), names.end());
            for (const auto& n : names) {
                if (n.rfind("PartType", 0) != 0) continue;
                const H5I_type_t k = kind_of(f, n);
                if (k != H5I_GROUP) return std::nullopt;               // h5py: a dataset has no .get
                const std::string c = n + "/Coordinates";
                if (H5Lexists(f, c.c_str(), H5P_DEFAULT) <= 0) continue;
                if (kind_of(f, c) != H5I_DATASET) return std::nullopt;  // a group named Coordinates has no shape
                const h5::Id d(H5Dopen2(f, c.c_str(), H5P_DEFAULT));
                const auto shape = h5::shape_of(d).dims;
                if (shape.size() == 2 && (shape[1] == 2 || shape[1] == 3)) return int(shape[1]);
            }
        } catch (const std::exception&) {
            return std::nullopt;
        }
        return std::nullopt;
    }
    if (input_type == 111 || input_type == 112) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return std::nullopt;
        // the first two lines in text mode (universal newlines)
        std::string buf;
        char ch;
        int lines = 0;
        std::string second;
        while (lines < 2 && f.get(ch)) {
            if (ch == '\r') {
                if (f.peek() == '\n') f.get(ch);
                lines++;
            } else if (ch == '\n') {
                lines++;
            } else if (lines == 1) {
                second.push_back(ch);
            }
        }
        std::string t = runlog::utf8_replace(second);
        std::replace(t.begin(), t.end(), ',', ' ');
        const size_t n = runlog::py_split(t).size();
        return n == 4 || n == 6 ? std::optional<int>(int(n / 2)) : std::nullopt;
    }
    return std::nullopt;
}

std::optional<double> hdf5_boxsize(const std::string& path) {
    const auto b = header_attr(path, "BoxSize");
    return b && *b > 0 ? b : std::nullopt;
}

std::optional<double> hdf5_redshift(const std::string& path) { return header_attr(path, "Redshift"); }

std::optional<bool> hdf5_has(const std::string& path, const std::string& dataset) {
    try {
        const h5::Id f = open_quiet(path);
        if (!f.ok()) return std::nullopt;
        for (const auto& n : root_names(f)) {
            if (n.rfind("PartType", 0) != 0) continue;
            // h5py's 'in' on a 1D dataset compares the name with its values: never equal
            if (kind_of(f, n) != H5I_GROUP) continue;
            const h5::Id g(H5Oopen(f, n.c_str(), H5P_DEFAULT));
            if (has_path(g, dataset)) return true;
        }
        return false;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::vector<std::string> extra_options(const std::string& text) {
    auto v = runlog::shlex_split(text);
    return v ? *v : std::vector<std::string>{};
}

// ------------------------------------------------------------------------------------------------ the Custom job
CustomSpec::CustomSpec() {
    fields = {"density_a", "velocity_a", "dispersion_a"};
    caustics = false;
    output_dir = custom_out_default();
}

void CustomSpec::normalise() {
    if (quality.empty()) quality = kQualityDefault;
    favor = job_favor(*this);
    advanced = advanced_object(clean_advanced(advanced, advanced_keys()));
}

CustomSpec CustomSpec::from_dict(const json::object& d) {
    CustomSpec s;
    auto str = [&](const char* k, std::string& out) {
        if (const json::value* v = d.if_contains(k); v && v->is_string()) out = std::string(v->as_string());
    };
    auto boolean = [&](const char* k, bool& out) {
        if (const json::value* v = d.if_contains(k)) out = truthy(*v);
    };
    auto integer = [&](const char* k, int64_t& out) {
        if (const json::value* v = d.if_contains(k))
            if (const auto i = runlog::py_int(*v)) out = *i;
    };
    auto real = [&](const char* k, double& out) {
        if (const json::value* v = d.if_contains(k))
            if (const auto f = runlog::py_float(*v)) out = *f;
    };
    auto reals = [&](const char* k, std::vector<double>& out) {
        if (const json::value* v = d.if_contains(k); v && v->is_array()) {
            out.clear();
            for (const auto& x : v->as_array())
                if (const auto f = runlog::py_float(x)) out.push_back(*f);
        }
    };
    auto strs = [&](const char* k, std::vector<std::string>& out) {
        if (const json::value* v = d.if_contains(k); v && v->is_array()) {
            out.clear();
            for (const auto& x : v->as_array()) out.push_back(machine::py_str(x));
        }
    };
    str("input_file", s.input_file);
    integer("input_type", s.input_type);
    integer("dim", s.dim_);
    real("mpc_unit", s.mpc_unit);
    boolean("periodic", s.periodic);
    reals("box", s.box);
    str("estimator", s.estimator_);
    str("lagrangian", s.lagrangian);
    str("lagrangian_file", s.lagrangian_file);
    integer("grid", s.grid);
    str("quality", s.quality);
    str("favor", s.favor);
    strs("fields", s.fields);
    str("run_mode", s.run_mode);
    boolean("vertex_mass", s.vertex_mass);
    boolean("caustics", s.caustics);
    boolean("caustic_cusps", s.caustic_cusps);
    str("precision", s.precision);
    real("alpha_shape", s.alpha_shape);
    str("scalar_dataset", s.scalar_dataset);
    str("output_dir", s.output_dir);
    str("output_name", s.output_name);
    str("scratch_dir", s.scratch_dir);
    str("tess_cache", s.tess_cache);
    str("sample_points", s.sample_points);
    boolean("pts_vel_grad", s.pts_vel_grad);
    reals("window", s.window);
    real("halo_release", s.halo_release_);
    boolean("per_stream", s.per_stream);
    boolean("per_stream_ids", s.per_stream_ids);
    str("elements", s.elements);
    str("lattice_sites", s.lattice_sites);
    integer("subdivide", s.subdivide);
    integer("cell_streams", s.cell_streams);
    boolean("flat_tets", s.flat_tets);
    str("extra_args", s.extra_args);
    integer("demo_n", s.demo_n);
    str("demo_file", s.demo_file);
    if (const json::value* v = d.if_contains("advanced")) s.advanced = *v;
    s.normalise();
    return s;
}

json::object CustomSpec::to_dict() const {
    auto nums = [](const std::vector<double>& v) {
        json::array a;
        for (const double x : v) a.emplace_back(x);
        return a;
    };
    json::object d;
    d["input_file"] = input_file;
    d["input_type"] = input_type;
    d["dim"] = dim_;
    d["mpc_unit"] = mpc_unit;
    d["periodic"] = periodic;
    d["box"] = nums(box);
    d["estimator"] = estimator_;
    d["lagrangian"] = lagrangian;
    d["lagrangian_file"] = lagrangian_file;
    d["grid"] = grid;
    d["quality"] = quality;
    d["favor"] = favor;
    d["fields"] = str_array(fields);
    d["run_mode"] = run_mode;
    d["vertex_mass"] = vertex_mass;
    d["caustics"] = caustics;
    d["caustic_cusps"] = caustic_cusps;
    d["precision"] = precision;
    d["alpha_shape"] = alpha_shape;
    d["scalar_dataset"] = scalar_dataset;
    d["output_dir"] = output_dir;
    d["output_name"] = output_name;
    d["scratch_dir"] = scratch_dir;
    d["tess_cache"] = tess_cache;
    d["sample_points"] = sample_points;
    d["pts_vel_grad"] = pts_vel_grad;
    d["window"] = nums(window);
    d["halo_release"] = halo_release_;
    d["per_stream"] = per_stream;
    d["per_stream_ids"] = per_stream_ids;
    // (the cells and per-stream values only when set: a job without them saves as the launcher's did)
    if (elements != "delaunay") d["elements"] = elements;
    if (lattice_sites != "positions") d["lattice_sites"] = lattice_sites;
    if (subdivide != 2) d["subdivide"] = subdivide;
    if (cell_streams != 0) d["cell_streams"] = cell_streams;
    if (flat_tets) d["flat_tets"] = true;
    d["extra_args"] = extra_args;
    d["demo_n"] = demo_n;
    d["demo_file"] = demo_file;
    const Advanced adv = job_advanced(*this);
    if (!adv.empty()) d["advanced"] = advanced_object(adv);
    return d;
}

std::string CustomSpec::memory_key() const {
    return memory_key_of(*this, {"output_dir", "output_name", "demo_n", "demo_file", "tess_cache"});
}

std::set<std::string> CustomSpec::extra_device_flags() const {
    std::set<std::string> out;
    for (const auto& t : extra_options(extra_args)) {
        const std::string n = option_name(t);
        if (n == "--gpu" || (estimator_ == "ps" && n == "--gpu-share")) out.insert(n);
    }
    return out;
}
std::optional<bool> CustomSpec::extra_names_route() const {
    for (const auto& t : extra_options(extra_args)) {
        if (t.rfind("--", 0) != 0) continue;
        const std::string n = option_name(t);
        if (n == "--face-gradient" || n == "--per-tet-gradient") return true;
    }
    return false;
}
std::optional<bool> CustomSpec::extra_names_merge() const {
    for (const auto& t : extra_options(extra_args))
        if (option_name(t) == "--ps-merge") return true;
    return false;
}

std::string CustomSpec::name() const {
    const std::string n = py_strip(output_name);
    if (!n.empty()) return n;
    return input_file.empty() ? "output" : stem_of(input_file);
}

std::string CustomSpec::output_root() const {
    const std::string n = name();
    return lamina_is_abs(n) ? py_path(n) : join(expanded(output_dir), n);
}

std::string CustomSpec::binary() const { return join(places().repo, binary_name(estimator_, precision, int(dim_))); }

std::vector<std::string> CustomSpec::own_command() const {
    const QualityMode m = mode();
    const bool ps = estimator_ == "ps", three = dim_ != 2;
    // the lattice cells and the per-stream records deposit on the CPU: no GPU options for them
    const bool cpu_only = ps && (lattice() || cell_streams > 0);
    const bool gpu = m.gpu.value_or(false) && three && extra_device_flags().empty() && !cpu_only;
    std::vector<std::string> a = {binary(),        expanded(input_file), output_root(),       "--grid",
                                  std::to_string(grid), "--input-format", std::to_string(input_type), "--mpc-unit",
                                  g_text(mpc_unit)};
    a.insert(a.end(), {"--run-mode", run_mode});
    if (periodic) a.push_back("--periodic");
    if (int64_t(box.size()) == 2 * dim_) {
        a.push_back("--box");
        for (const double v : box) a.push_back(g_text(v));
    }
    std::vector<std::string> fs = ps ? fields : dtfe_fields(fields);
    if (!scalar_dataset.empty() && !contains(fs, "scalar_a")) fs.push_back("scalar_a");
    a.push_back("--field");
    a.insert(a.end(), fs.begin(), fs.end());
    if (!scalar_dataset.empty()) a.insert(a.end(), {"--scalar-dataset", scalar_dataset});
    if (!tess_cache.empty()) a.insert(a.end(), {"--tessellation-cache", expanded(tess_cache)});
    if (ps) {
        if (m.deposit == "exact") a.push_back("--exact");
        else a.insert(a.end(), {"--sampled", "--subsamples", std::to_string(m.nsub)});
        if (lagrangian == "separate" && !lagrangian_file.empty())
            a.insert(a.end(), {"--ps-lagrangian-input", expanded(lagrangian_file)});
        // (lattice cells take each sub-tetrahedron's own gradient: no route flag, the binary refuses the face route)
        const std::string route = three && !*extra_names_route() && !lattice() ? face_gradient_env(*this) : "";
        const std::pair<bool, const char*> flags[] = {{gpu, "--gpu"},
                                                      {vertex_mass, "--ps-vertex-mass"},
                                                      {caustics, "--ps-caustics"},
                                                      {caustic_cusps, "--ps-caustic-cusps"},
                                                      {route == "1", "--face-gradient"},
                                                      {route == "0", "--per-tet-gradient"},
                                                      {m.parallel_triangulation && three, "--parallel-triangulation"}};
        for (const auto& [on, flag] : flags)
            if (on) a.push_back(flag);
        if (m.deposit == "exact" && m.gpu != std::optional<bool>(false) && extra_device_flags().empty() &&
            !cpu_only && gpu_built("ps", precision, int(dim_)))
            a.insert(a.end(), {"--gpu-share", m.gpu_share});
        if (lattice()) {
            a.insert(a.end(), {"--ps-elements", elements});
            if (subdivide != 2) a.insert(a.end(), {"--ps-subdivide", std::to_string(subdivide)});
            if (lattice_sites != "positions") a.push_back("--ps-lattice-ids");
            if (lattice_sites == "ids_auto") a.insert(a.end(), {"--ps-lattice-tiles", "auto"});
        }
        if (cell_streams > 0) a.insert(a.end(), {"--ps-cell-streams", std::to_string(cell_streams)});
        if (flat_tets) a.push_back("--ps-flat-tets");
        if (!periodic && alpha_shape != 3.0) a.insert(a.end(), {"--ps-alpha-shape", g_text(alpha_shape)});
        if (!m.ordered_merge) a.insert(a.end(), {"--ps-merge", "completion-order"});
        else if (!*extra_names_merge()) a.insert(a.end(), {"--ps-merge", "index-order"});
        if (halo_release_ > 0) a.insert(a.end(), {"--ps-halo-release", num(halo_release_)});
        if (int64_t(window.size()) == 2 * dim_) {
            a.push_back("--grid-window");
            for (const double v : window) a.push_back(num(v));
        }
    } else {
        if (gpu) a.push_back("--gpu");
        a.push_back(m.deposit == "exact" ? "--exact" : "--sampled");
        a.insert(a.end(), {"--padding", g_text(kStandardPadding)});
    }
    const int64_t part = lattice() ? 0 : job_partition(*this), conc = job_concurrency(*this);   // (the lattice: no partitions)
    if (part > 0) {
        a.push_back("--partition");
        for (int64_t k = 0; k < dim_; k++) a.push_back(std::to_string(part));
    }
    if (conc > 0) a.insert(a.end(), {"--max-concurrent", std::to_string(conc)});
    if (!scratch_dir.empty()) a.insert(a.end(), {"--scratch-dir", expanded(scratch_dir)});
    if (!sample_points.empty()) {
        a.insert(a.end(), {"--sample-points", expanded(sample_points)});
        if (pts_vel_grad) a.push_back("--pts-vel-grad");
        if (ps && per_stream) a.push_back("--ps-per-stream");
        if (ps && per_stream_ids) a.push_back("--ps-per-stream-ids");
    }
    return a;
}

std::vector<std::string> CustomSpec::command() const {
    auto a = own_command();
    const auto e = extra_options(extra_args);
    a.insert(a.end(), e.begin(), e.end());
    return a;
}

bool CustomSpec::demo_pending() const {
    if (input_file.empty() || demo_n <= 0 || demo_file.empty()) return false;
    const std::string f = expanded(input_file);
    return f == expanded(demo_file) && !is_file(f);
}

Env CustomSpec::run_env() const {
    Env env;
    const Env opts = run_option_env(*this);
    for (const auto& [k, v] : opts.items())
        if (k != "TESSELLATION_CACHE") env.set(k, v);
    env.set("LAMINA_FACE_GRADIENT", "");
    env.update(gpu_pin_env(mode().gpu));
    return env;
}

Step CustomSpec::check_step() const {
    const std::string n = input_file.empty() ? "" : name_of(input_file);
    auto argv = command();
    argv.push_back("--auto-tune-report");
    return Step{"memory check " + (n.empty() ? std::string("?") : n), argv, run_env(), "", ""};
}

std::vector<Step> CustomSpec::steps() const {
    std::vector<Step> out;
    if (demo_pending()) {
        const std::string demo = expanded(input_file);
        out.push_back(Step{"create the demo folder", {"mkdir", "-p", parent_of(demo)}, Env{}, "", ""});
        // lamina demo-snapshot writes tests/generate_ps_test_data.py's particles without Python; the script stays for a
        // checkout whose setup built no lamina (2D or double precision only)
        const std::string lamina = places().repo + "/lamina";
        std::vector<std::string> g;
        if (is_file(lamina))
            g = {lamina, "demo-snapshot"};
        else
            g = {analysis_python(), places().repo + "/tests/generate_ps_test_data.py"};
        g.insert(g.end(), {"--out", demo, "--n", std::to_string(demo_n), "--box", "100", "--amplitude-factor", "1.5",
                           "--crossed-waves"});
        if (dim_ == 2) g.insert(g.end(), {"--dim", "2"});
        out.push_back(Step{"generate the demo snapshot (" + std::to_string(demo_n) + (dim_ == 2 ? kSquare : kCube) +
                               " particles, crossed waves)",
                           g, Env{}, "", ""});
    }
    const std::string root = output_root();
    if (!is_dir(parent_of(root)) && parent_of(root) != parent_of(expanded(input_file)))
        out.push_back(Step{"create the output folder", {"mkdir", "-p", parent_of(root)}, Env{}, "", ""});
    const std::string n = input_file.empty() ? "" : name_of(input_file);
    out.push_back(Step{name_of(binary()) + " " + (n.empty() ? std::string("?") : n), command(), run_env(),
                       root + ".runlog", ""});
    return out;
}

json::object CustomSpec::settings_sidecar() const {
    json::object d = to_dict();
    const std::string f = expanded(input_file);
    d["input_file"] = f;
    if (!lagrangian_file.empty()) d["lagrangian_file"] = expanded(lagrangian_file);
    if (lagrangian != "separate") d["lagrangian_file"] = "";
    json::array bm;
    if (int64_t(box.size()) == 2 * dim_ && mpc_unit > 0) {
        for (const double v : box) bm.emplace_back(v / mpc_unit);
    } else if (is_file(f) && input_type == 105 && mpc_unit > 0) {
        if (const auto b = hdf5_boxsize(f))
            for (int64_t k = 0; k < dim_; k++) {
                bm.emplace_back(0.0);
                bm.emplace_back(*b / mpc_unit);
            }
    }
    d["box_mpc"] = bm;
    const auto z = is_file(f) && input_type == 105 ? hdf5_redshift(f) : std::nullopt;
    d["redshift"] = z ? json::value(*z) : json::value(nullptr);
    return d;
}

namespace {
// the cells and per-stream values: what PS-DTFE refuses at its start (user_options.cc), said on the tab first
Problems new_method_problems(const CustomSpec& s) {
    Problems out;
    const bool ps = s.estimator() == "ps";
    const bool any = s.elements != "delaunay" || s.cell_streams > 0 || s.flat_tets;
    if (!ps) {
        if (any)
            out.emplace_back("info", "curved cells, per-stream values and flat tetrahedra are PS-DTFE options: this "
                                     "standard-DTFE run leaves them out");
        return out;
    }
    if (!one_of(kElements, s.elements))
        out.emplace_back("error", "unknown cells '" + s.elements + "' (delaunay, quadratic or lattice-linear)");
    if (!one_of(kLatticeSites, s.lattice_sites))
        out.emplace_back("error", "unknown lattice sites '" + s.lattice_sites + "' (positions, ids or ids_auto)");
    const bool exact = s.mode().deposit == "exact";
    if (s.lattice()) {
        const std::string what = s.elements == "quadratic" ? "curved cells" : "straight lattice cells";
        if (s.dim() != 3) out.emplace_back("error", what + " are 3D only");
        if (!s.periodic) out.emplace_back("error", what + " need a periodic box: the particle lattice wraps around it");
        if (!exact) out.emplace_back("error", what + " deposit exactly: choose Exact");
        std::vector<std::string> other;          // (named as the Fields group labels them)
        for (const auto& f : s.fields) {
            bool known = false;
            for (const auto& [name, text] : texts::ps_fields()) known = known || name == f;
            if (!known) other.push_back(f);
        }
        if (!other.empty())
            out.emplace_back("error", what + " write the density, velocity, its gradient (divergence, shear, "
                                             "vorticity) and dispersion only: untick " + joined(other, ", "));
        if (!s.sample_points.empty()) out.emplace_back("error", what + " write grids only: clear the sample points");
        if (s.caustic_cusps) out.emplace_back("error", what + " mark folds only (no cusps): untick the cusps");
        if (s.halo_release() > 0) out.emplace_back("error", what + " do not take the halo release: set it off");
        if (!(1 <= s.subdivide && s.subdivide <= 16))
            out.emplace_back("error", "the subdivision takes 1 to 16 sub-cubes per particle spacing");
        if (s.lattice_sites == "positions")
            out.emplace_back("info", what + " find each particle's lattice site from its initial position, which must "
                                         "lie within 0.45 spacings of a site: an initial-conditions snapshot at high "
                                         "redshift, or the ParticleIDs");
    }
    if (s.cell_streams > 0) {
        if (s.dim() != 3) out.emplace_back("error", "per-stream values are 3D only");
        if (!exact) out.emplace_back("error", "per-stream values come from the exact deposit: choose Exact");
        if (!contains(s.fields, "density_a") || !contains(s.fields, "velocity_a"))
            out.emplace_back("error", "per-stream values need the density and velocity: tick both");
        if (!s.sample_points.empty())
            out.emplace_back("error", "per-stream values are written for the grid: clear the sample points");
        if (s.cell_streams < 2 || s.cell_streams > 1000000)
            out.emplace_back("error", "per-stream values keep 2 or more streams a cell");
        if (!s.lattice() && s.window.empty() && s.grid >= 512)
            out.emplace_back("warning", "per-stream values on the whole " + std::to_string(s.grid) + kCube +
                                            " grid keep tens of bytes for every tetrahedron piece of every cell (about 1 TB "
                                            "for TNG50-3 at 512\xC2\xB3): set a grid window, or a smaller grid");
    }
    if (s.flat_tets && s.lattice())
        out.emplace_back("info", "flat tetrahedra: the lattice cells thicken their flat sub-tetrahedra anyway");
    return out;
}
}  // namespace

Problems CustomSpec::problems() const {
    Problems out;
    const bool ps = estimator_ == "ps";
    if (input_file.empty()) return {{"error", "no snapshot file chosen"}};
    const std::string f = expanded(input_file);
    const bool pending = demo_pending();
    if (!is_file(f) && !pending) out.emplace_back("error", "snapshot file not found: " + f);
    if (std::find(std::begin(kInputTypes), std::end(kInputTypes), input_type) == std::end(kInputTypes))
        out.emplace_back("error", "unknown input type " + std::to_string(input_type));
    const int64_t d = dim_;
    if (d != 3 && d != 2) {
        out.emplace_back("error", "unknown dimension " + std::to_string(d) + " (2 or 3)");
        return out;
    }
    const auto found = is_file(f) ? snapshot_dim(f, input_type) : std::nullopt;
    if (found && *found != d) {
        const std::string n = std::to_string(*found);
        out.emplace_back("error", "this snapshot is " + n + "D (its coordinates have " + n +
                                      " columns): set the dimensions to " + n + "D");
    }
    if (ps && input_type != 105 && input_type != 101)
        out.emplace_back("error", "the phase-space estimator needs a Gadget snapshot (particle IDs and "
                                  "initial positions); use standard DTFE for this format");
    if (mpc_unit <= 0) out.emplace_back("error", "the length unit must be positive (1 Mpc in the file's units)");
    if (alpha_shape < 0)
        out.emplace_back("error",
                         "the alpha shape takes a number of mean particle spacings >= 0 (0 keeps the whole hull)");
    for (auto& p : precision_problems(estimator_, precision, int(d))) out.push_back(p);
    if (!box.empty()) {
        bool bad = int64_t(box.size()) != 2 * d;
        for (int64_t i = 0; !bad && i < d; i++) bad = box[2 * i + 1] <= box[2 * i];
        if (bad) {
            const std::string names = std::string("xlo xhi ylo yhi") + (d == 3 ? " zlo zhi" : "");
            out.emplace_back("error", "the box needs " + std::to_string(2 * d) + " numbers, " + names +
                                          ", each hi > lo");
        } else {
            double lo = box[0];
            for (const double v : box)
                if (v < lo) lo = v;
            if (lo < 0)
                out.emplace_back("error", "box corners must be >= 0 (the binary's option parser reads a negative "
                                          "number as an option): shift the coordinates, or leave the box to the header");
        }
    }
    if (ps && is_file(f) && (input_type == 105 || input_type == 101)) {
        // (a binary Gadget file never holds the initial positions)
        const auto has_ic = input_type == 101 ? std::optional<bool>(false) : hdf5_has(f, "InitialCoordinates");
        // (lattice sites from the ParticleIDs alone need no initial positions)
        const bool ids_only = lattice() && lattice_sites == "ids";
        if (lagrangian == "file" && has_ic == std::optional<bool>(false) && !ids_only)
            out.emplace_back("error", "this snapshot stores no 'InitialCoordinates': choose the initial-"
                                      "conditions file, or use standard DTFE");
        if (lagrangian == "separate" && (lagrangian_file.empty() || !is_file(expanded(lagrangian_file))))
            out.emplace_back("error", "choose the initial-conditions file (the particles' Lagrangian positions)");
        if (!scalar_dataset.empty() && input_type == 105 && hdf5_has(f, scalar_dataset) == std::optional<bool>(false))
            out.emplace_back("error", "no dataset '" + scalar_dataset + "' in the snapshot's particle groups");
    }
    if (!scalar_dataset.empty() && input_type != 105)
        out.emplace_back("error", "a per-particle scalar dataset needs Gadget HDF5 input");
    const int64_t hi = d == 2 || (ps && !window.empty()) ? 65536 : 4096;      // (a window: the cells inside it count)
    if (!(8 <= grid && grid <= hi))
        out.emplace_back("error", "grid " + std::to_string(grid) + (d == 2 ? kSquare : kCube) + " is outside 8.." +
                                      std::to_string(hi));
    if (ps && fields.empty()) out.emplace_back("error", "no fields selected");
    if (!ps && dtfe_fields(fields).empty())
        out.emplace_back("error", "no field standard DTFE computes is ticked (the velocity dispersion is PS-DTFE's)");
    const std::string nm = name();
    bool bad_name = false;
    for (char c : nm) bad_name = bad_name || c == '/' || py_space(c);
    if (bad_name) out.emplace_back("error", "output name must be a single word (no spaces or '/')");
    const std::string od = expanded(output_dir);
    if (py_strip(output_dir).empty()) out.emplace_back("error", "choose an output folder");
    else if (od.find("Mobile Documents") != std::string::npos)
        out.emplace_back("warning", "the output folder is in iCloud Drive: grids are large, and syncing them "
                                    "is slow, so a local folder is better");
    if (!is_file(binary()) && precision == "single") {
        const std::string bn = name_of(binary());
        const std::string how = d == 3 ? "'make " + bn + "'" : "'" + build_hint("single", 2) + "'";
        out.emplace_back("error", bn + " is not built (Setup, or " + how + ")");
    }
    for (auto& p : scratch_problems(scratch_dir)) out.push_back(p);
    for (auto& p : run_option_problems(*this)) out.push_back(p);
    for (auto& p : advanced_problems(*this)) out.push_back(p);
    if (!sample_points.empty() && !is_file(expanded(sample_points)))
        out.emplace_back("error", "sample-points file not found: " + sample_points);
    if (!window.empty()) {
        if (!ps) {
            out.emplace_back("info", "the window is a PS-DTFE option: this standard-DTFE run ignores it");
        } else {
            bool bad = int64_t(window.size()) != 2 * d;
            for (const double v : window) bad = bad || !std::isfinite(v);
            for (int64_t i = 0; !bad && i < d; i++) bad = window[2 * i + 1] <= window[2 * i];
            if (bad)
                out.emplace_back("error", "the window needs " + std::to_string(2 * d) +
                                              " numbers in Mpc, each upper > lower");
        }
    }
    if ((per_stream || per_stream_ids) && sample_points.empty())
        out.emplace_back("warning", "the per-stream outputs apply to sample points: choose a points file (or they do "
                                    "nothing)");
    if (!ps && (per_stream || per_stream_ids || halo_release_ > 0))
        out.emplace_back("info", "per-stream outputs and the halo release are PS-DTFE options: this standard-DTFE run "
                                 "leaves them out");
    for (auto& p : new_method_problems(*this)) out.push_back(p);
    if (ps)
        for (auto& p : quality_problems(*this, !*extra_names_route())) out.push_back(p);
    if (exists(join(parent_of(output_root()), nm + ".a_den")))
        out.emplace_back("info", "'" + nm + "' already has outputs in this folder: they will be overwritten");
    if (!py_strip(extra_args).empty()) {
        const auto extra = runlog::shlex_split(extra_args);
        if (!extra) {
            out.emplace_back("error", "the extra options do not parse (" + shlex_error(extra_args) +
                                          "): close the quotes");
        } else {
            auto names = [](const std::vector<std::string>& tokens) {
                std::set<std::string> found;
                for (const auto& t : tokens) {
                    if (t.rfind("--", 0) != 0) continue;
                    const std::string n = option_name(t);
                    found.insert(n == "--exact" || n == "--sampled" ? "--exact / --sampled" : n);
                }
                return found;
            };
            const auto mine = names(own_command()), theirs = names(*extra);
            std::vector<std::string> twice;
            for (const auto& n : theirs)
                if (mine.count(n)) twice.push_back(n);
            if (!twice.empty())
                out.emplace_back("error", "the extra options repeat " + joined(twice, ", ") +
                                              ", which the tab sets already (the program takes each option once): "
                                              "change it on the tab");
            if (!ps && theirs.count("--gpu-share"))
                out.emplace_back("error", "the extra options' --gpu-share is a PS-DTFE option, which standard DTFE "
                                          "refuses at the start: take it out");
        }
    }
    for (auto& p : busy_problems()) out.push_back(p);
    return out;
}

double window_share(const CustomSpec& s) {
    const size_t n = size_t(2 * s.dim_);
    if (s.estimator_ != "ps" || s.window.size() != n || s.mpc_unit <= 0) return 1.0;
    std::optional<double> side;
    if (s.box.size() != n && s.input_type == 105) side = hdf5_boxsize(expanded(s.input_file));
    if (s.box.size() != n && s.input_type == 101) {
        try {
            side = gadgetbin::Reader(expanded(s.input_file)).header().box;
        } catch (const std::exception&) {   // (PS-DTFE says what is wrong with the file)
        }
    }
    double part = 1.0;
    for (size_t k = 0; k < n; k += 2) {
        const double len = (s.box.size() == n ? s.box[k + 1] - s.box[k] : side.value_or(0.0)) / s.mpc_unit;
        if (!(len > 0)) return 1.0;
        part *= std::clamp((s.window[k + 1] - s.window[k]) / len, 0.0, 1.0);
    }
    return part;
}

std::string CustomSpec::summary() const {
    const std::string mode_text = run_mode == "balanced" ? "" : ", " + run_mode;
    std::string quality_text = ", " + quality_name(one_of(kQualities, quality) ? quality : kQualityDefault);
    const std::string fav = mode().favor;
    if (!fav.empty()) quality_text += " (" + favor_name(fav) + ")";
    const std::string sep = " \xC2\xB7 ";
    const std::string est = estimator_ == "ps" ? "PS-DTFE" : "DTFE";
    std::string methods;                                  // (the cells and per-stream values, when set)
    if (lattice()) methods += elements == "quadratic" ? ", curved cells" : ", straight lattice cells";
    if (estimator_ == "ps" && cell_streams > 0) methods += ", per-stream values";
    return "Custom snapshot" + sep + (input_file.empty() ? "" : name_of(input_file)) + sep + est + " " +
           std::to_string(grid) + (dim_ == 2 ? kSquare : kCube) + quality_text + mode_text + methods + " -> " +
           output_root();
}

}  // namespace lamina::jobs
