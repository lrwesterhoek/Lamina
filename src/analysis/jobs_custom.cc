// The launcher's Custom job (see jobs.h): runspec_custom.py's CustomSpec, the program itself on the user's own snapshot
// file, and the snapshot-file probes it uses.
#include "../posix_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>

#include <hdf5.h>

#include "../gadget_binary.h"
#include "explore_zoom.h"
#include "fieldset.h"
#include "h5util.h"
#include "jobs.h"
#include "jobs_detail.h"
#include "launcher_text.h"
#include "preset_needs.h"
#include "proc.h"
#include "run_layout.h"
#include "tess_cache.h"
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

h5::Id open_quiet(const std::string& path) {
    const h5::Gate gate;
    h5::quiet();
    return h5::Id(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
}

// the root's link names in name order (h5py's keys())
std::vector<std::string> root_names(hid_t f) {
    const h5::Gate gate;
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
    const h5::Gate gate;
    const hid_t o = H5Oopen(loc, name.c_str(), H5P_DEFAULT);
    if (o < 0) return H5I_BADID;
    const H5I_type_t t = H5Iget_type(o);
    H5Oclose(o);
    return t;
}

// 'path in group' as h5py answers it: every link along the path exists
bool has_path(hid_t loc, const std::string& path) {
    if (path.empty()) return false;
    const h5::Gate gate;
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
    const h5::Gate gate;
    try {
        const h5::Id f = open_quiet(path);
        if (!f.ok()) throw Unread{};
        if (!has_path(f, "Header")) return std::nullopt;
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
    return remembered_value(path, std::string("header-value:") + name, [path, name] { return header_attr_read(path, name); });
}

// An answer that an HDF5 file gives itself, remembered like its header's numbers; 'ask' gets the open file
std::optional<double> hdf5_answer(const std::string& path, const std::string& what, const std::function<std::optional<double>(hid_t)>& ask) {
    return remembered_value(path, what, [path, ask]() -> std::optional<double> {
        const h5::Gate gate;
        const h5::Id f = open_quiet(path);
        if (!f.ok()) throw Unread{};
        try {
            return ask(f);
        } catch (const std::exception&) {
            return std::nullopt;
        }
    });
}
// (nullopt: the file cannot be read now)
std::optional<bool> is_hdf5(const std::string& path) {
    const auto is = remembered_value(path, "hdf5-file", [path]() -> std::optional<double> {
        const h5::Gate gate;
        h5::quiet();
        const htri_t yes = H5Fis_hdf5(path.c_str());
        if (yes < 0) throw Unread{};
        return yes > 0;
    });
    return is ? std::optional<bool>(*is > 0) : std::nullopt;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ probes
std::vector<std::string> own_files_places(const std::string& data_root) {
    const std::string root = expanded(data_root);
    std::vector<std::string> out = {join(runs::home_folder(), runs::kOwnFiles[0]), join(runlog::expand_user("~"), "DTFE-output")};
    if (root_ok(data_root)) out.insert(out.begin(), {join(root, runs::kOwnFiles[0]), join(root, runs::kOwnFiles[1])});
    return out;
}
std::string own_files_folder(const std::string& data_root) {
    const auto p = own_files_places(data_root);
    return !is_dir(p[0]) && is_dir(p[1]) ? p[1] : p[0];
}
std::string custom_out_default() { return own_files_folder(""); }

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
        const auto dim = hdf5_answer(p, "coordinates-dim", [](hid_t f) -> std::optional<double> {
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
                if (shape.size() == 2 && (shape[1] == 2 || shape[1] == 3)) return double(shape[1]);
            }
            return std::nullopt;
        });
        return dim ? std::optional<int>(int(*dim)) : std::nullopt;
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
    const auto has = hdf5_answer(path, "particles-have:" + dataset, [dataset](hid_t f) -> std::optional<double> {
        for (const auto& n : root_names(f)) {
            if (n.rfind("PartType", 0) != 0) continue;
            // h5py's 'in' on a 1D dataset compares the name with its values: never equal
            if (kind_of(f, n) != H5I_GROUP) continue;
            const h5::Id g(H5Oopen(f, n.c_str(), H5P_DEFAULT));
            if (has_path(g, dataset)) return 1.0;
        }
        return 0.0;
    });
    return has ? std::optional<bool>(*has > 0) : std::nullopt;
}

FileTells file_tells(const std::string& path) {
    const std::string p = expanded(path);
    FileTells t;
    if (is_file(p)) {
        const std::optional<bool> hdf5 = is_hdf5(p);
        t.unread = !hdf5;
        if (hdf5 && *hdf5) {
            t.input_type = 105;
            t.dim = snapshot_dim(p);
            t.box = hdf5_boxsize(p);
            t.initial_positions = hdf5_has(p, "InitialCoordinates");
        } else if (gadgetbin::format_of(p) > 0) {
            t.input_type = 101;
            t.initial_positions = false;
            for (const int cols : {3, 2}) try {
                const gadgetbin::Reader file(p, cols);
                if (file.header().box > 0) t.box = file.header().box;
                t.dim = cols;
                break;
            } catch (const std::exception&) {
            }
        }
    }
    return t;
}

double CustomSpec::box_mpc() const {
    if (!(mpc_unit > 0)) return 0;
    if (int64_t(box.size()) == 2 * dim_) return (box[1] - box[0]) / mpc_unit;
    const FileTells t = box.empty() ? file_tells(input_file) : FileTells();
    return t.box ? *t.box / mpc_unit : 0;
}

std::string mpc_text(double v) {
    char b[40];
    std::snprintf(b, sizeof b, v >= 1000 ? "%.0f Mpc" : "%.4g Mpc", v);
    return b;
}

std::vector<std::string> extra_options(const std::string& text) {
    auto v = runlog::shlex_split(text);
    return v ? *v : std::vector<std::string>{};
}

// ------------------------------------------------------------------------------------------------ the Custom job
CustomSpec::CustomSpec() {
    fields = kDefaultFields;
    output_dir = custom_out_default();
}

void CustomSpec::normalise() {
    if (quality.empty()) quality = kQualityDefault;
    if (elements == "smooth") quality = "smooth", elements = "delaunay";      // (the settings beside a run's grids: settings_sidecar)
    advanced = advanced_object(clean_advanced(advanced, advanced_keys()));
    prefix_of_quality(output_name, *this);
}

namespace {
constexpr const char* kStartsAsGiven = "--ps-starts-as-given";
bool starts_as_given(const CustomSpec& s) {
    const auto theirs = extra_options(s.extra_args);
    return s.smooth() && std::find(theirs.begin(), theirs.end(), kStartsAsGiven) != theirs.end();
}
}  // namespace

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
    str("tess_folder", s.tess_folder);
    boolean("keep_tess", s.keep_tess);
    boolean("brick_grids", s.brick_grids);
    str("mean_field_extra", s.mean_field_extra);
    str("tables", s.tables);
    str("stream_twins", s.stream_twins);
    str("density_weighted", s.density_weighted);
    boolean("start_over", s.start_over);
    boolean("after_steps", s.after_steps);
    if (!d.contains("after_steps") && !d.contains("stream_twins")) s.stream_twins = "all";      // (saved before these keys: every run wrote them)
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
    if (const json::value* v = d.if_contains("smooth_sites"); v && s.elements == "smooth") {      // (as settings_sidecar has them)
        json::object o = s.advanced.is_object() ? s.advanced.as_object() : json::object();
        if (!o.contains("smooth_sites")) o["smooth_sites"] = *v;
        s.advanced = o;
    }
    s.normalise();
    if (const json::value* v = d.if_contains("starts_as_given"); v && truthy(*v) && s.smooth() && !starts_as_given(s))
        s.extra_args += (s.extra_args.empty() ? "" : " ") + std::string(kStartsAsGiven);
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
    // (the steps after the run and what else a simulation's grids get, only when set)
    if (!tess_folder.empty()) d["tess_folder"] = tess_folder;
    if (keep_tess) d["keep_tess"] = true;
    if (!brick_grids) d["brick_grids"] = false;
    if (!mean_field_extra.empty()) d["mean_field_extra"] = mean_field_extra;
    if (!tables.empty()) d["tables"] = tables;
    if (!stream_twins.empty()) d["stream_twins"] = stream_twins;
    if (!density_weighted.empty()) d["density_weighted"] = density_weighted;
    if (start_over) d["start_over"] = true;
    d["after_steps"] = after_steps;
    d["extra_args"] = extra_args;
    d["demo_n"] = demo_n;
    d["demo_file"] = demo_file;
    const Advanced adv = job_advanced(*this);
    if (!adv.empty()) d["advanced"] = advanced_object(adv);
    return d;
}

std::string CustomSpec::memory_key() const {
    return memory_key_of(*this, {"output_dir", "output_name", "demo_n", "demo_file", "tess_cache", "tess_folder",
                                "brick_grids", "tables", "start_over", "after_steps"});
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

std::string CustomSpec::sheet_folder() const {
    if (!smooth() || !keep_tess || !tess_cache.empty()) return "";
    if (!tess_folder.empty()) return expanded(tess_folder);
    const std::string near = parent_of(output_root()), above = is_dir(near) ? near : nearest_folder(near);     // (the job makes 'near')
    const std::string kept = explore::default_cache_dir(above);
    return kept == tessellation_folder(above) ? tessellation_folder(near) : kept;
}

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
    const std::vector<std::string> ticked = ticked_fields();
    CustomSpec grids = *this;
    if (!whole_box()) grids.mean_field_extra.clear();
    std::vector<std::string> fs = lattice() ? ticked : grids.run_fields();
    const bool added = fs.size() > ticked.size();
    if (!scalar_dataset.empty() && !contains(fs, "scalar_a")) fs.push_back("scalar_a");
    a.push_back("--field");
    a.insert(a.end(), fs.begin(), fs.end());
    if (added) a.push_back("--exact-extras-cpu-only");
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
                                                      {vertex_mass && !smooth(), "--ps-vertex-mass"},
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
            a.insert(a.end(), {"--ps-elements", cells()});
        }
        if (smooth()) {
            if (const double sites = job_smooth_sites(*this); sites > 0) a.insert(a.end(), {"--ps-smooth-sites", g_text(sites)});
            if (const std::string sheet = sheet_folder(); !sheet.empty()) a.insert(a.end(), {"--tessellation-cache", sheet});
        } else if (lattice()) {
            if (subdivide != 2) a.insert(a.end(), {"--ps-subdivide", std::to_string(subdivide)});
            if (lattice_sites != "positions") a.push_back("--ps-lattice-ids");
            if (lattice_sites == "ids_auto") a.insert(a.end(), {"--ps-lattice-tiles", "auto"});
        }
        if (cell_streams > 0) a.insert(a.end(), {"--ps-cell-streams", std::to_string(cell_streams)});
        if (flat_tets && !smooth()) a.push_back("--ps-flat-tets");
        // (none ticked: not made at all, which '--ps-stream-twins none' alone does not say)
        const auto theirs = extra_options(extra_args);
        const bool named = std::any_of(theirs.begin(), theirs.end(), [](const std::string& t) {
            const std::string o = option_name(t);
            return o == "--ps-no-stream-average" || o == "--ps-stream-twins";
        });
        const auto w = words(stream_twins);
        const bool all = std::set<std::string>(w.begin(), w.end()) == std::set<std::string>{"divergence", "gradient", "shear", "vorticity"};
        if (three && !named && !all && !smooth() && stream_twins != "all") {
            a.push_back(w.empty() ? "--ps-no-stream-average" : "--ps-stream-twins");
            a.insert(a.end(), w.begin(), w.end());
        }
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

std::vector<std::string> copies_args(bool coarse, const std::string& bricks) {
    std::vector<std::string> a;
    if (coarse) {
        a.push_back("--coarse-copies");
        for (const int lv : kCoarseLevels) a.push_back(std::to_string(lv));
    }
    if (bricks != "0") a.insert(a.end(), {"--fast-read-copies", bricks == "all" ? "all" : "main", "--keep-free-gb", keep_free_gb()});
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
    return Step{(n.empty() ? std::string("?") : n) + ": memory check", argv, run_env(), "", ""};
}

std::vector<std::string> CustomSpec::ticked_fields() const { return estimator_ == "ps" ? fields : dtfe_fields(fields); }

std::string CustomSpec::after_driver() const {
    return after_steps && dim_ == 3 ? estimator_ : "";
}

bool CustomSpec::whole_box() const { return dim_ == 3 && periodic && (window.empty() || estimator_ != "ps"); }

std::vector<std::string> CustomSpec::after_fields() const {
    return after_driver() == "ps" && mean_field_grids && whole_box() ? mean_field_wanted(fields) : std::vector<std::string>{};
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
        out.push_back(Step{"make the demo snapshot", g, Env{}, "", ""});
    }
    const std::string root = output_root();
    if (!is_dir(parent_of(root)) && parent_of(root) != parent_of(expanded(input_file)))
        out.push_back(Step{"create the output folder", {"mkdir", "-p", parent_of(root)}, Env{}, "", ""});
    if (const std::string sheet = sheet_folder(); !sheet.empty() && !is_dir(sheet))
        out.push_back(Step{"create the tessellation folder", {"mkdir", "-p", sheet}, Env{}, "", ""});
    const std::string n = input_file.empty() ? "" : name_of(input_file);
    const std::string label = n.empty() ? std::string("?") : n;
    auto argv = command();
    if (!start_over && is_file(checkpoint_dir(root, scratch_dir.empty() ? "" : expanded(scratch_dir)) + "/checkpoint"))
        argv.push_back("--resume");
    // the copies that the step after the run would make of its grids: with them, where no option of the user's own says so
    const bool copies = !after_driver().empty() && grid >= 512 && (window.empty() || estimator_ != "ps");
    if (copies && std::none_of(argv.begin(), argv.end(), [](const std::string& a) {
            const std::string name = option_name(a);
            return name == "--coarse-copies" || name == "--fast-read-copies" || name == "--keep-free-gb";
        })) {
        const auto made = copies_args(estimator_ == "ps", brick_grids ? "1" : "0");
        argv.insert(argv.end(), made.begin(), made.end());
    }
    out.push_back(Step{label + ": grids", argv, run_env(), root + ".runlog", ""});
    if (const std::string driver = after_driver(); !driver.empty()) {
        Env env = after_run_env(*this);
        if (!whole_box()) {                                // (a derivative over the box needs all of it, TNG's own fields and the tables too)
            env.set("MEAN_FIELD_GRIDS", "0");
            env.set("MEAN_FIELD_EXTRA", "");
            env.set("TNG_FIELDS", "");
            env.set("EXPLORE_TABLES", "");
        }
        const bool part = !window.empty() && estimator_ == "ps";
        env.set("GRID_SIZE", part ? "0" : std::to_string(grid));                                     // (a window: no copies)
        if (part) env.set("VOIDS", "0");
        if (smooth()) env.set("KEEP_TESSELLATION", "0");                                             // (its sheet: own_command)
        env.set("FIELDS", joined(ticked_fields(), " "));
        out.push_back(Step{label + ": extra grids and copies", {places().repo + "/lamina", "run", "after", driver, root}, env, "",
                           out.back().label});
    }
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
    if (smooth()) {                              // (as Explore's zoom reads the cells it cuts again)
        for (const char* k : {"lattice_sites", "subdivide"}) d.erase(k);
        d["elements"] = "smooth";
        if (const double sites = job_smooth_sites(*this); sites > 0) d["smooth_sites"] = sites;
        if (starts_as_given(*this)) d["starts_as_given"] = true;
    }
    const auto z = is_file(f) && input_type == 105 ? hdf5_redshift(f) : std::nullopt;
    d["redshift"] = z ? json::value(*z) : json::value(nullptr);
    return d;
}

namespace {
// the cells and per-stream values: what PS-DTFE refuses at its start (user_options.cc), said on the tab first
Problems new_method_problems(const CustomSpec& s) {
    Problems out;
    if (s.estimator() != "ps") return out;
    if (!one_of(kElements, s.elements))
        out.emplace_back("error", "Cells: unknown value " + s.elements);
    if (!one_of(kLatticeSites, s.lattice_sites))
        out.emplace_back("error", "Lattice sites: unknown value " + s.lattice_sites);
    const bool exact = s.mode().deposit == "exact";
    if (s.lattice()) {
        const std::string what = s.smooth() ? "Smooth cells" : s.elements == "quadratic" ? "Curved cells" : "Straight cells";
        if (s.dim() != 3) out.emplace_back("error", what + " are 3D only");
        if (!s.periodic) out.emplace_back("error", what + " need a periodic box");
        if (!exact) out.emplace_back("error", what + " need Exact");
        std::vector<std::string> other;          // (named as the Fields group labels them)
        for (const auto& f : s.fields) {
            bool known = false;
            for (const auto& [name, text] : texts::ps_fields()) known = known || name == f;
            if (!known) other.push_back(texts::field_label(f, f));
        }
        if (!other.empty())
            out.emplace_back("error", what + " cannot write " + joined(other, ", ") + ": untick " + (other.size() > 1 ? "them" : "it"));
        if (!s.sample_points.empty()) out.emplace_back("error", what + " take no sample points: clear them");
        if (s.caustic_cusps) out.emplace_back("error", what + " mark no cusps: choose folds");
        if (s.halo_release() > 0) out.emplace_back("error", what + " take no halo release: turn it off");
        if (!s.smooth() && !(1 <= s.subdivide && s.subdivide <= 16))
            out.emplace_back("error", "Sub-cubes per spacing must be 1 to 16");
    }
    if (s.smooth()) {
        const std::string snapshot = expanded(s.input_file), starts = s.lagrangian == "separate" ? expanded(s.lagrangian_file) : "";
        if (s.input_type != 105) out.emplace_back("error", "Smooth needs a Gadget HDF5 snapshot");
        else if (is_file(snapshot) && hdf5_answer(snapshot, "zoom", [](hid_t f) { return std::optional(has_path(f, "Zoom") ? 1.0 : 0.0); }).value_or(0) > 0)
            out.emplace_back("error", "Smooth takes no zoom simulations: choose Exact");
        if (is_file(starts) && is_hdf5(starts) == std::optional<bool>(false))
            out.emplace_back("error", "Smooth needs the initial positions in an HDF5 file");
        double least = 0, most = 0;
        if (s.box.size() == 6)
            for (int k = 0; k < 3; k++) {
                const double side = s.box[2 * k + 1] - s.box[2 * k];
                least = k ? std::min(least, side) : side, most = std::max(most, side);
            }
        if (most - least > 1e-6 * most) out.emplace_back("error", "Smooth needs a box with equal sides");
    }
    if (s.cell_streams > 0) {
        if (s.dim() != 3) out.emplace_back("error", "Per-stream values are 3D only");
        if (!exact) out.emplace_back("error", "Per-stream values need Exact");
        if (!contains(s.fields, "density_a") || !contains(s.fields, "velocity_a"))
            out.emplace_back("error", "Per-stream values need the density and velocity: tick both");
        if (!s.sample_points.empty())
            out.emplace_back("error", "Per-stream values take no sample points: clear them");
        if (s.cell_streams < 2 || s.cell_streams > 1000000)
            out.emplace_back("error", "Per-stream values keep at least 2 streams a cell");
        if (!s.lattice() && s.window.empty() && s.grid >= 512)
            out.emplace_back("warning", "Per-stream values on the whole " + std::to_string(s.grid) + kCube + " grid need much memory: set a grid window");
    }
    return out;
}
}  // namespace

Problems CustomSpec::problems() const {
    Problems out;
    const bool ps = estimator_ == "ps";
    if (input_file.empty()) return {{"hint", "Choose a snapshot file"}};
    const std::string f = expanded(input_file);
    const bool pending = demo_pending();
    if (!is_file(f) && !pending) out.emplace_back("error", "Snapshot file not found: " + f);
    if (std::find(std::begin(kInputTypes), std::end(kInputTypes), input_type) == std::end(kInputTypes))
        out.emplace_back("error", "Format: unknown value " + std::to_string(input_type));
    const int64_t d = dim_;
    if (d != 3 && d != 2) {
        out.emplace_back("error", "Dimensions: unknown value " + std::to_string(d) + ", choose 2 or 3");
        return out;
    }
    const auto found = is_file(f) ? snapshot_dim(f, input_type) : std::nullopt;
    if (found && *found != d) {
        const std::string n = std::to_string(*found);
        out.emplace_back("error", "This snapshot is " + n + "D: set the dimensions to " + n + "D");
    }
    if (ps && input_type != 105 && input_type != 101)
        out.emplace_back("error", "PS-DTFE needs a Gadget snapshot: choose standard DTFE");
    if (mpc_unit <= 0) out.emplace_back("error", "The length unit must be above 0");
    if (const double wide = box_mpc(); wide > 0 && (wide < kSmallBoxMpc || wide > kLargeBoxMpc))
        out.emplace_back("warning", "The box is " + mpc_text(wide) + " wide: check the length unit");
    if (alpha_shape < 0)
        out.emplace_back("error", "The alpha shape must be 0 or more");
    for (auto& p : precision_problems(estimator_, precision, int(d))) out.push_back(p);
    if (!box.empty()) {
        bool bad = int64_t(box.size()) != 2 * d;
        for (int64_t i = 0; !bad && i < d; i++) bad = box[2 * i + 1] <= box[2 * i];
        if (bad) {
            const std::string names = std::string("xlo xhi ylo yhi") + (d == 3 ? " zlo zhi" : "");
            out.emplace_back("error", "The box needs " + std::to_string(2 * d) + " numbers: " + names +
                                          ", each hi > lo");
        } else {
            double lo = box[0];
            for (const double v : box)
                if (v < lo) lo = v;
            if (lo < 0)
                out.emplace_back("error", "Box corners must be ≥ 0: shift the coordinates, or leave the box empty");
        }
    }
    if (ps && is_file(f) && (input_type == 105 || input_type == 101)) {
        // (a binary Gadget file never holds the initial positions)
        const auto has_ic = input_type == 101 ? std::optional<bool>(false) : hdf5_has(f, "InitialCoordinates");
        // (lattice sites from the ParticleIDs alone need no initial positions)
        const bool ids_only = lattice() && !smooth() && lattice_sites == "ids";
        if (lagrangian == "file" && has_ic == std::optional<bool>(false) && !ids_only)
            out.emplace_back("error", "This snapshot has no initial positions: choose their file, or standard DTFE");
        if (lagrangian == "separate" && (lagrangian_file.empty() || !is_file(expanded(lagrangian_file))))
            out.emplace_back("error", "Choose the file with the initial positions");
        if (!scalar_dataset.empty() && input_type == 105 && hdf5_has(f, scalar_dataset) == std::optional<bool>(false))
            out.emplace_back("error", "This snapshot has no '" + scalar_dataset + "'");
    }
    if (!scalar_dataset.empty() && input_type != 105)
        out.emplace_back("error", "Per-particle values need a Gadget HDF5 file");
    const int64_t hi = d == 2 || (ps && !window.empty()) ? 65536 : 4096;      // (a window: the cells inside it count)
    if (!(8 <= grid && grid <= hi))
        out.emplace_back("error", "Grid " + std::to_string(grid) + (d == 2 ? kSquare : kCube) + ": choose 8 to " +
                                      std::to_string(hi));
    if (ps && fields.empty()) out.emplace_back("error", "Tick at least one field");
    if (!ps && dtfe_fields(fields).empty())
        out.emplace_back("error", "Tick a field that standard DTFE has (dispersion needs PS-DTFE)");
    const std::string nm = name();
    bool bad_name = false;
    for (char c : nm) bad_name = bad_name || c == '/' || py_space(c);
    if (bad_name) out.emplace_back("error", "The output prefix must be one word, without /");
    const std::string od = expanded(output_dir);
    if (py_strip(output_dir).empty()) out.emplace_back("error", "Choose an output folder");
    else if (od.find("Mobile Documents") != std::string::npos)
        out.emplace_back("warning", "The output folder is on iCloud Drive: a local one is faster");
    if (!is_file(binary()) && precision == "single") out.emplace_back("error", not_built(estimator_, precision, int(d)));
    for (auto& p : scratch_problems(scratch_dir)) out.push_back(p);
    for (auto& p : run_option_problems(*this)) out.push_back(p);
    for (auto& p : advanced_problems(*this)) out.push_back(p);
    if (!sample_points.empty() && !is_file(expanded(sample_points)))
        out.emplace_back("error", "Sample points file not found: " + sample_points);
    if (ps && !window.empty()) {
        bool bad = int64_t(window.size()) != 2 * d;
        for (const double v : window) bad = bad || !std::isfinite(v);
        for (int64_t i = 0; !bad && i < d; i++) bad = window[2 * i + 1] <= window[2 * i];
        if (bad)
            out.emplace_back("error", "The grid window needs " + std::to_string(2 * d) + " numbers in Mpc, each upper > lower");
    }
    for (auto& p : new_method_problems(*this)) out.push_back(p);
    if (!ps && quality == "smooth") out.emplace_back("error", "Smooth needs PS-DTFE");
    if (ps)
        for (auto& p : quality_problems(*this, !*extra_names_route())) out.push_back(p);
    if (exists(join(parent_of(output_root()), nm + ".a_den")))
        out.emplace_back("warning", "'" + nm + "' exists in this folder: the run overwrites it");
    if (!py_strip(extra_args).empty()) {
        const auto extra = runlog::shlex_split(extra_args);
        if (!extra) {
            out.emplace_back("error", "Extra options: close the quotes");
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
                out.emplace_back("error", "Extra options: " + joined(twice, ", ") + (twice.size() > 1 ? " are" : " is") + " already set on the tab");
            if (!ps && theirs.count("--gpu-share")) out.emplace_back("error", "Extra options: --gpu-share needs PS-DTFE, take it out");
        }
    }
    return out;
}

double particles_in(const std::string& snapshot) {
    if (const auto n = snapshot_particles(snapshot)) return double(*n);
    try {
        double n = 0;
        const gadgetbin::Reader file(snapshot);
        for (const uint32_t k : file.header().npart_total) n += double(k);
        return n;
    } catch (const std::exception&) {
        return 0;
    }
}

runlog::EstimateQuery earlier_runs_query(const JobSpec& s, const std::string& sim, int64_t grid, double points) {
    const QualityMode m = s.mode();
    runlog::EstimateQuery q;
    q.sim = sim;
    q.grid = grid;
    q.particles = double(dm_particles(sim).value_or(0));
    q.points = points;
    q.estimator = s.estimator();
    q.gpu = m.gpu;
    q.sliced = points > 0;
    q.precision = job_precision(s);
    q.run_mode = s.run_mode;
    q.exact = m.deposit == "exact";
    if (s.estimator() == "ps" && m.deposit == "sampled") q.nsub = m.nsub;
    std::vector<std::string> cells;
    if (s.smooth()) cells = {"--ps-elements", "smooth"};
    if (const double sites = job_smooth_sites(s); sites > 0) cells.insert(cells.end(), {"--ps-smooth-sites", g_text(sites)});
    q.method = runlog::method_text(job_partition(s), !s.tess_cache.empty() && !s.smooth(), cells);
    q.fields = s.run_fields();
    return q;
}

namespace {
// The tessellation 'lamina explore keep-tessellation' keeps of a snapshot: its folder, and the bytes a run would add there
// (0: there already, or in another folder Explore looks in), and whether the memory holds it in partitions only. One answer
// kept for as long as the snapshot and those folders stay as they are.
struct Keeps {
    std::string cache;
    double bytes = 0;
    bool split = false;
};
Keeps tessellation_to_keep(const std::string& sim_path, const std::string& data_root, int64_t snap, bool ps,
                           const std::string& chosen, const std::string& scratch) {
    const std::string folder = join(sim_path, "snapdir_" + snap3(snap)), input = join(folder, "combined_" + snap3(snap) + ".hdf5");
    Keeps out;
    out.cache = explore::default_cache_dir(folder, {chosen, ""});
    const auto roots = explore::ic_search_roots(data_root);
    std::string looked;
    for (const auto& d : explore::kept_cache_dirs(folder, {chosen, scratch}, roots)) {
        std::error_code ec;
        const auto when = static_cast<long long>(std::filesystem::last_write_time(d, ec).time_since_epoch().count());
        looked += "|" + d + "|" + (ec ? "" : std::to_string(when));
    }
    static std::mutex m;
    static std::map<std::string, std::pair<double, bool>> known;
    const std::string key = input + "|" + file_stamp(input) + "|" + std::to_string(ps) + looked;
    const std::lock_guard<std::mutex> lock(m);
    if (known.size() > 2000) known.clear();
    auto it = known.find(key);
    if (it == known.end()) {
        TessRun run;
        run.snapshot = input, run.lagrangian = ps ? explore::find_ics(sim_path, roots) : "", run.phase_space = ps;
        const std::string kept = explore::kept_cache_dir(run, folder, {chosen, scratch}, roots);
        const bool ready = tessellation_state(kept, input, run.lagrangian, std::nullopt, ps).ready;
        const auto cost = ready ? std::nullopt : server_cost(input, ps);
        const std::pair<double, bool> found{ready ? 0 : cost ? cost->disk_bytes(true, compact_alone(ps, true, 3)) : 1, cost && cost->split};
        if (!ready && !cost) {                       // (its header cannot be read, or not yet)
            out.bytes = found.first;
            return out;
        }
        it = known.emplace(key, found).first;
    }
    out.bytes = it->second.first, out.split = it->second.second;
    return out;
}
}  // namespace

std::optional<times::Expected> snapshots_time(const JobSpec& s, const std::vector<runlog::RunRecord>& runs,
                                              const std::string& sim, const std::string& data_root,
                                              const std::vector<int64_t>& snapshots, int64_t grid, double points) {
    if (snapshots.empty()) return std::nullopt;
    const bool ps = s.estimator() == "ps";
    runlog::EstimateQuery q = earlier_runs_query(s, sim, grid, points);
    if (!(q.particles > 0)) {
        const std::string n = snap3(snapshots.front());
        q.particles = particles_in(join(sim_dir(sim, data_root), "snapdir_" + n + "/combined_" + n + ".hdf5"));
    }
    auto all = runlog::time_estimate(runs, q);
    if (!all) return std::nullopt;
    all->seconds *= double(snapshots.size());
    const auto add = [&](times::Timing want, const char* kind, size_t n) {
        want.kind = kind, want.what = sim;
        const auto t = times::expect(want);
        all->rough = all->rough || !t || t->rough;
        if (t) all->seconds += t->seconds * double(n);
    };
    times::Timing after, tess;
    after.kind = "after grids", after.what = sim, after.cells = std::pow(double(grid), 3);
    // (the run makes the copies of its grids with them, and the steps after it those of the grids that they add, if any; the older
    // times are of steps that made them all)
    const auto like = [&](const char* coarse, const char* bricks) {
        return s.estimator() + ": " + times::steps_after(ps && s.mean_field_grids, s.mean_field_extra, ps && grid >= 512 ? coarse : "0",
                                                         s.brick_grids && grid >= 512 ? bricks : "0", true, s.tng_fields,
                                                         explore::needs::without(s.tables, explore::needs::kFates));
    };
    for (const std::string& way : {like("rest", "0"), like("0", "0"), like("1", "1")})
        if (after.like = way; times::expect(after)) break;
    add(after, "after grids", snapshots.size());
    if (snapshots.size() > 1 && explore::needs::has(s.tables, explore::needs::kFates)) {
        times::Timing fates;                       // (a table a snapshot, each over all of them)
        fates.cells = after.cells * double(snapshots.size());
        add(fates, "void fates", snapshots.size());
    }
    if (s.keep_tess && !s.smooth()) {               // (the smooth sheet: kept by the run itself)
        // (a PS-DTFE run in partitions writes it itself, as it goes: tool_run.cc keep_flat_args; exact averages on the CPU go in
        // partitions from kFlatMinN particles on, the others where the memory asks for it)
        const bool writes = ps && q.precision == "single" && s.tess_cache.empty() && job_partition(s) != 1;
        const bool splits = q.exact && !q.gpu && q.particles >= memory_budget::kFlatMinN;
        // (each while it leaves the disk its free space)
        size_t fresh = 0;
        double taken = 0;
        const auto* grids = dynamic_cast<const RunSpec*>(&s);
        const auto* pipeline = dynamic_cast<const PipelineSpec*>(&s);
        const std::string scratch = grids ? grids->scratch_dir : pipeline ? pipeline->scratch_dir : "";
        for (const int64_t n : snapshots) {
            const Keeps k = tessellation_to_keep(sim_dir(sim, data_root), data_root, n, ps, s.tess_folder.empty() ? s.tess_cache : s.tess_folder, scratch);
            if (!(k.bytes > 0) || disk_free_bytes(nearest_folder(k.cache)) - taken - k.bytes < keep_free_bytes(nearest_folder(k.cache))) continue;
            taken += k.bytes;
            if (!writes || !(splits || k.split || job_partition(s) > 1)) fresh++;
        }
        tess.like = s.estimator(), tess.particles = q.particles;
        if (fresh) add(tess, "tessellation", fresh);
    }
    return all;
}

std::string CustomSpec::summary() const {
    const std::string mode_text = run_mode == "balanced" ? "" : ", " + run_mode;
    std::string quality_text = ", " + quality_name(one_of(kQualities, quality) ? quality : kQualityDefault);
    const std::string sep = " \xC2\xB7 ";
    const std::string est = estimator_ == "ps" ? "PS-DTFE" : "standard DTFE";
    std::string methods;                                  // (the cells and per-stream values, when set)
    if (lattice() && !smooth()) methods += elements == "quadratic" ? ", curved cells" : ", straight cells";
    if (estimator_ == "ps" && cell_streams > 0) methods += ", per-stream values";
    return "Own file" + sep + (input_file.empty() ? "" : name_of(input_file)) + sep + est + " " +
           std::to_string(grid) + (dim_ == 2 ? kSquare : kCube) + quality_text + mode_text + methods + " -> " +
           output_root();
}

}  // namespace lamina::jobs
