// The launcher's Pipeline job (see jobs.h): runspec_pipeline.py's PipelineSpec, and the helpers the Pipeline, Custom
// and Plots jobs share (the figures folder, typed lists, the plane window and sidecar).
#include "../posix_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include "explore_server.h"
#include "jobs.h"
#include "jobs_detail.h"
#include "preset_needs.h"
#include "proc.h"
#include "util.h"
#include "../env_knobs.h"

namespace lamina::jobs {

using namespace detail;
using runlog::py_space;
using runlog::py_strip;

// ------------------------------------------------------------------------------------------------ shared helpers
std::string figures_root() {
    const char* e = ::Env::value("LAMINA_FIGURES_ROOT");
    return py_path(e && *e ? std::string(e) : places().repo + "/python/figures");
}

std::string analysis_python() {
    if (const std::string found = python_place(true); !found.empty()) return found;
    const std::string w = which("python3");
    return w.empty() ? "python3" : w;
}

std::vector<std::string> words(const std::string& text) {
    std::string t = text;
    std::replace(t.begin(), t.end(), ',', ' ');
    return runlog::py_split(t);
}

Env plot_env(const std::string& data_root, const std::string& sim) {
    Env e;
    e.set("LAMINA_DATA_ROOT", data_root);
    e.set("LAMINA_SIM", sim);
    e.set("MPLBACKEND", "Agg");
    return e;
}

std::string slice_axes(const std::string& axis) { return axis == "x" ? "yz" : axis == "y" ? "zx" : "xy"; }

std::optional<std::vector<double>> window_values(const std::string& text, const std::string& axis) {
    const auto parts = words(text);
    if (parts.empty()) return std::nullopt;
    const std::string u(1, slice_axes(axis)[0]), v(1, slice_axes(axis)[1]);
    if (parts.size() != 4)
        throw std::invalid_argument("Plane window: four numbers, " + u + "0 " + u + "1 " + v + "0 " + v + "1");
    std::vector<double> vals;
    for (const auto& p : parts) {
        const auto v = runlog::py_float_text(p);
        if (!v) throw std::invalid_argument("Plane window: '" + p + "' is not a number");
        vals.push_back(*v);
    }
    // min(vals) < 0 as Python's min sees it (a NaN first stays the minimum; later ones never compare smaller)
    double lo = vals[0];
    for (size_t k = 1; k < 4; k++)
        if (vals[k] < lo) lo = vals[k];
    if (lo < 0 || !(vals[1] > vals[0] && vals[3] > vals[2]))
        throw std::invalid_argument("Plane window: " + u + "1 above " + u + "0, " + v + "1 above " + v + "0, none negative");
    return vals;
}

namespace {
// float(side[k]) / int(side.get(k, d)) as plane_geometry_matches reads them: nullopt where Python raises
std::optional<double> side_float(const json::object& o, const char* k, std::optional<double> dflt) {
    const json::value* v = o.if_contains(k);
    if (!v) return dflt;
    if (v->is_null() || v->is_array() || v->is_object()) return std::nullopt;
    return runlog::py_float(*v);
}
std::optional<int64_t> side_int(const json::object& o, const char* k, int64_t dflt) {
    const json::value* v = o.if_contains(k);
    if (!v) return dflt;
    if (v->is_null() || v->is_array() || v->is_object()) return std::nullopt;
    if (v->is_string()) return runlog::py_int_text(std::string_view(v->as_string()));
    return runlog::py_int(*v);
}
}  // namespace

bool plane_geometry_matches(const json::value& sv, std::optional<double> center, int64_t planes, double thickness,
                            int64_t supersample, const std::optional<std::vector<double>>& window) {
    if (!sv.is_object()) return false;
    const json::object& side = sv.as_object();
    if (!side.contains("box")) return false;
    const auto box = side_float(side, "box", std::nullopt);
    if (!box) return false;
    if (center) {
        const auto c = side_float(side, "center", std::nullopt);
        if (!c) return false;
        if (std::fabs(*c - *center) > 1e-9) return false;
    }
    const auto pl = side_int(side, "planes", 1), ss = side_int(side, "supersample", 1);
    if (!pl || !ss) return false;
    if (*pl != planes || *ss != supersample) return false;
    if (planes > 1) {
        const auto t = side_float(side, "thickness", 0.0);
        if (!t) return false;
        if (std::fabs(*t - thickness) > 1e-9) return false;
    }
    const double defaults[4] = {0.0, *box, 0.0, *box};
    const char* keys[4] = {"u0", "u1", "v0", "v1"};
    for (int i = 0; i < 4; i++) {
        const double want = window ? (*window)[i] : defaults[i];
        const auto have = side_float(side, keys[i], defaults[i]);
        if (!have) return false;
        if (!(std::fabs(*have - want) <= 1e-9 * std::max(1.0, std::fabs(want)))) return false;
    }
    return true;
}

int64_t plane_points(const std::string& path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return 0;
    return int64_t(st.st_size) / 24;
}

namespace {

std::optional<json::value> read_json(const std::string& path) {
    if (!is_file(path)) return std::nullopt;
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::nullopt;
    std::stringstream ss;
    ss << f.rdbuf();
    boost::system::error_code ec;
    json::value v = parse_json(ss.str(), ec);
    if (ec) return std::nullopt;
    return v;
}

// os.stat(p).st_mtime as CPython makes it (seconds + nanoseconds * 1e-9, in double)
std::optional<double> mtime_of(const std::string& p) {
    struct stat st;
    if (::stat(p.c_str(), &st) != 0) return std::nullopt;
#ifdef __APPLE__
    return double(st.st_mtimespec.tv_sec) + double(st.st_mtimespec.tv_nsec) * 1e-9;
#else
    return double(st.st_mtim.tv_sec) + double(st.st_mtim.tv_nsec) * 1e-9;
#endif
}
std::optional<int64_t> size_of(const std::string& p) {
    struct stat st;
    if (::stat(p.c_str(), &st) != 0) return std::nullopt;
    return int64_t(st.st_size);
}

std::vector<std::string> list_dir(const std::string& d) {
    std::vector<std::string> out;
    if (DIR* dir = ::opendir(d.c_str())) {
        while (const dirent* e = ::readdir(dir)) {
            const std::string n = e->d_name;
            if (n != "." && n != "..") out.push_back(n);
        }
        ::closedir(dir);
    }
    return out;
}

// glob 'snapdir_*/combined_[0-9][0-9][0-9].hdf5' under sp, sorted as pathlib sorts the paths (by their parts)
std::vector<std::pair<std::string, std::string>> combined_files(const std::string& sp) {
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& d : list_dir(sp)) {
        if (d.rfind("snapdir_", 0) != 0 || !is_dir(join(sp, d))) continue;
        for (const auto& f : list_dir(join(sp, d))) {
            if (f.size() != 17 || f.rfind("combined_", 0) != 0 || f.compare(12, 5, ".hdf5") != 0) continue;
            if (!std::isdigit(static_cast<unsigned char>(f[9])) || !std::isdigit(static_cast<unsigned char>(f[10])) ||
                !std::isdigit(static_cast<unsigned char>(f[11])))
                continue;
            out.emplace_back(d, f);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string with_suffix(const std::string& p, const std::string& suffix) {   // Path.with_suffix
    const auto slash = p.rfind('/');
    const auto dot = p.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash + 1)) return p.substr(0, dot) + suffix;
    return p + suffix;
}

std::string joined(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (size_t k = 0; k < v.size(); k++) out += (k ? sep : "") + v[k];
    return out;
}

// the '--sample-points' file of a run's command: the unquoted path up to the next option
std::string points_file(const std::string& command) {
    const std::string option = "--sample-points ";
    const size_t k = command.find(option);
    if (k == std::string::npos) return "";
    const size_t a = k + option.size();
    return py_strip(command.substr(a, command.find(" --", a) - a));
}

std::string numbers_text(std::vector<int64_t> v) {                            // "33 99"
    std::sort(v.begin(), v.end());
    std::string out;
    for (const auto n : v) out += (out.empty() ? "" : " ") + std::to_string(n);
    return out;
}

// float(text) as Python reads a typed centre: nullopt where it raises
std::optional<double> centre_value(const std::string& text) { return runlog::py_float_text(text); }

// the snapshots whose run logs have the job's settings, as the pipeline's own dry run compares them. 'state': the times of
// the files that depends on
UpToDate made_with_settings(const PipelineSpec& s, const std::string& sim, int64_t n, const std::vector<int64_t>& snaps,
                            const std::string& state) {
    auto [argv, env] = s.command();
    env.set("SIMS", sim);
    env.set("NU", std::to_string(n));
    env.set("SNAPS", numbers_text(snaps));
    return ask_up_to_date("pipeline\n" + sim_dir(sim, s.data_root) + '\n' + std::to_string(n), argv, env, state);
}

}  // namespace

std::string plane_shape(const std::string& path) {
    const int64_t points = plane_points(path);
    if (const auto side = read_json(with_suffix(path, ".json")); side && side->is_object()) {
        const auto& o = side->as_object();
        const auto nu = side_int(o, "nu", 0), nv = side_int(o, "nv", 0), planes = side_int(o, "planes", 1), k = side_int(o, "supersample", 1);
        if (points > 0 && nu && nv && planes && k && *nu * *nv * *planes * *k * *k == points)
            return std::to_string(*nu) + (*nu == *nv ? "²" : " × " + std::to_string(*nv)) + " pixels" +
                   (*planes > 1 ? ", " + std::to_string(*planes) + " planes" : "") +
                   (*k > 1 ? ", " + std::to_string(*k) + " × " + std::to_string(*k) + " sub-samples" : "");
    }
    return explore::commas_text(points) + " pixels";
}

// ------------------------------------------------------------------------------------------------ the Pipeline job
PipelineSpec::PipelineSpec() {
    const char* r = ::Env::value("LAMINA_DATA_ROOT");
    data_root = r ? r : "";
    fields = kDefaultFields;
    figures_root_ = figures_root();
}

void PipelineSpec::normalise() {
    if (quality.empty()) quality = kQualityDefault;
    advanced = advanced_object(clean_advanced(advanced, advanced_keys()));
    prefix_of_quality(output_prefix, *this);
}

PipelineSpec PipelineSpec::from_dict(const json::object& d) {
    PipelineSpec s;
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
    auto strs = [&](const char* k, std::vector<std::string>& out) {
        if (const json::value* v = d.if_contains(k); v && v->is_array()) {
            out.clear();
            for (const auto& x : v->as_array()) out.push_back(machine::py_str(x));
        }
    };
    str("data_root", s.data_root);
    strs("sims", s.sims);
    if (const json::value* v = d.if_contains("snapshots"); v && v->is_array())
        for (const auto& x : v->as_array())
            if (const auto i = runlog::py_int(x)) s.snapshots.push_back(*i);
    boolean("own_snapshots", s.own_snapshots);
    boolean("slice", s.slice);
    integer("nu", s.nu);
    str("axis", s.axis);
    str("center", s.center);
    integer("planes", s.planes);
    real("thickness", s.thickness);
    integer("supersample", s.supersample);
    str("window", s.window_);
    boolean("vel_grad", s.vel_grad);
    integer("grid", s.grid);
    strs("fields", s.fields);
    str("quality", s.quality);
    str("run_mode", s.run_mode);
    boolean("caustics", s.caustics);
    boolean("caustic_cusps", s.caustic_cusps);
    str("tess_cache", s.tess_cache);
    str("tess_folder", s.tess_folder);
    boolean("keep_tess", s.keep_tess);
    boolean("brick_grids", s.brick_grids);
    boolean("mean_field_grids", s.mean_field_grids);
    str("mean_field_extra", s.mean_field_extra);
    str("tng_fields", s.tng_fields);
    str("tables", s.tables);
    str("stream_twins", s.stream_twins);
    str("density_weighted", s.density_weighted);
    boolean("start_over", s.start_over);
    str("output_prefix", s.output_prefix);
    str("scratch_dir", s.scratch_dir);
    boolean("force", s.force);
    boolean("plan_only", s.plan_only);
    boolean("render", s.render);
    str("render_fields", s.render_fields);
    str("render_project", s.render_project);
    real("render_smooth", s.render_smooth);
    real("render_smooth_derivatives", s.render_smooth_derivatives);
    boolean("render_fixed_range", s.render_fixed_range);
    boolean("render_force", s.render_force);
    if (const json::value* v = d.if_contains("maps"); v && v->is_object()) s.maps = *v;
    // a saved figures folder that is the old default (python/figures, saved verbatim) reads as today's default
    str("figures_root", s.figures_root_);
    if (!s.figures_root_.empty() && py_path(s.figures_root_) == py_path(places().repo + "/python/figures"))
        s.figures_root_ = figures_root();
    boolean("adaptive", s.adaptive);
    if (const json::value* v = d.if_contains("plan")) s.plan = *v;
    str("plan_key", s.plan_key);
    // (a key saved while jobs still had a 'favor': the runs are those of its default)
    boost::system::error_code ec;
    if (json::value key = parse_json(s.plan_key, ec); !ec && key.is_object())
        if (json::object& o = key.as_object(); o.contains("favor") && py_equal(o["favor"], json::value("accuracy"))) {
            o.erase("favor");
            if (s.keep_tess) o["keep_tess"] = true;          // (the keys of that time named it only where it was off)
            else o.erase("keep_tess");
            s.plan_key = py_json_dumps(sorted(key));
        }
    integer("plan_nu", s.plan_nu);
    if (const json::value* v = d.if_contains("advanced")) s.advanced = *v;
    s.normalise();
    return s;
}

std::vector<std::pair<int64_t, std::string>> values_of_slice(const std::string& sim_path, const std::string& bin) {
    std::vector<std::pair<int64_t, std::string>> out;
    const std::string values = ".pts_den";
    for (const auto& [d, f] : combined_files(sim_path))
        for (const auto& name : list_dir(join(sim_path, d))) {
            if (name.size() <= values.size() || with_suffix(name, values) != name) continue;
            const std::string root = join(join(sim_path, d), name.substr(0, name.size() - values.size()));
            const std::string file = points_file(runlog::parse_runlog(root + ".runlog").command);
            std::error_code ec;                            // (a folder that was moved: its name alone)
            if (name_of(file) == name_of(bin) && (!is_file(file) || !is_file(bin) || std::filesystem::equivalent(file, bin, ec)))
                out.emplace_back(std::stoll(f.substr(9, 3)), root);
        }
    return out;
}

json::object PipelineSpec::to_dict() const {
    json::array sv;
    for (const auto& x : sims) sv.emplace_back(x);
    json::object d;
    d["data_root"] = data_root;
    d["sims"] = sv;
    if (!snapshots.empty()) d["snapshots"] = json::array(snapshots.begin(), snapshots.end());   // (written only when set)
    if (own_snapshots) d["own_snapshots"] = true;                              // (written only when set)
    if (!slice) d["slice"] = false;                                            // (written only when off)
    d["nu"] = nu;
    d["axis"] = axis;
    d["center"] = center;
    d["planes"] = planes;
    d["thickness"] = thickness;
    d["supersample"] = supersample;
    d["window"] = window_;
    d["vel_grad"] = vel_grad;
    d["grid"] = grid;
    d["fields"] = str_array(fields);
    d["quality"] = quality;
    d["run_mode"] = run_mode;
    d["caustics"] = caustics;
    d["caustic_cusps"] = caustic_cusps;
    d["tess_cache"] = tess_cache;
    if (!tess_folder.empty()) d["tess_folder"] = tess_folder;
    d["keep_tess"] = keep_tess;
    if (!brick_grids) d["brick_grids"] = false;
    if (!mean_field_grids) d["mean_field_grids"] = false;
    if (!mean_field_extra.empty()) d["mean_field_extra"] = mean_field_extra;   // (written only when set)
    if (!tng_fields.empty()) d["tng_fields"] = tng_fields;                     // (written only when set)
    if (!tables.empty()) d["tables"] = tables;                                 // (written only when set)
    if (!stream_twins.empty()) d["stream_twins"] = stream_twins;               // (written only when set)
    if (!density_weighted.empty()) d["density_weighted"] = density_weighted;   // (written only when set)
    d["start_over"] = start_over;
    d["output_prefix"] = output_prefix;
    d["scratch_dir"] = scratch_dir;
    d["force"] = force;
    d["plan_only"] = plan_only;
    d["render"] = render;
    d["render_fields"] = render_fields;
    d["render_project"] = render_project;
    d["render_smooth"] = render_smooth;
    d["render_smooth_derivatives"] = render_smooth_derivatives;
    d["render_fixed_range"] = render_fixed_range;
    d["render_force"] = render_force;
    if (maps.is_object()) d["maps"] = maps;                                    // (written only when set)
    d["figures_root"] = figures_root_;
    d["adaptive"] = adaptive;
    d["plan"] = plan;
    d["plan_key"] = plan_key;
    if (plan_nu) d["plan_nu"] = plan_nu;                                       // (written only when set)
    const Advanced adv = job_advanced(*this);
    if (!adv.empty()) d["advanced"] = advanced_object(adv);
    return d;
}

std::string PipelineSpec::memory_key() const {
    std::vector<std::string> ignore = {"sims",         "snapshots", "own_snapshots", "maps", "nu", "force",  "plan_only", "adaptive",  "plan",
                                       "plan_key",     "plan_nu", "figures_root", "center", "thickness",
                                       "start_over",   "tess_folder", "brick_grids", "mean_field_grids", "mean_field_extra",
                                       "tng_fields",   "tables"};
    for (const char* k : kPipelineRenderKeys) ignore.push_back(k);
    return memory_key_of(*this, ignore);
}

std::string PipelineSpec::plane_json(const std::string& sim, int64_t n) const {
    return join(sim_dir(sim, data_root), "hires_plane_" + axis + std::to_string(n ? n : nu) + ".json");
}

std::vector<int64_t> PipelineSpec::adaptive_sizes() const {
    std::vector<int64_t> sizes;
    for (int64_t n = nu; n >= kAdaptiveMinNu; n /= 2) sizes.push_back(n);
    if (sizes.empty()) sizes.push_back(nu);
    return sizes;
}

std::optional<int64_t> PipelineSpec::planned_nu(const std::string& sim, int64_t snap) const {
    if (!plan.is_object()) return std::nullopt;
    const json::value* p = plan.as_object().if_contains(sim);
    if (!p || !p->is_object()) return std::nullopt;
    const json::value* v = p->as_object().if_contains(snap3(snap));
    if (!v || !truthy(*v)) return std::nullopt;
    return runlog::py_int(*v);
}

bool PipelineSpec::planned() const {
    return adaptive && slice && (!plan_nu || plan_nu == nu) && plan_key == memory_key();
}

int64_t PipelineSpec::plane_points(int64_t n) const {
    n = n ? n : nu;
    std::optional<std::vector<double>> w;
    try {
        w = window();
    } catch (const std::invalid_argument&) {
        w.reset();
    }
    const int64_t nv = !w ? n : std::max<int64_t>(2, int64_t(std::nearbyint(double(n) * ((*w)[3] - (*w)[2]) /
                                                                             ((*w)[1] - (*w)[0]))));
    return planes * n * nv * supersample * supersample;
}

std::optional<bool> PipelineSpec::plane_matches(const std::string& sim, int64_t n) const {
    const auto side = read_json(plane_json(sim, n));
    if (!side) return false;
    std::optional<std::vector<double>> w;
    std::optional<double> c;
    try {
        w = window();
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
    if (!py_strip(center).empty()) {
        c = centre_value(center);
        if (!c) return std::nullopt;
    }
    return plane_geometry_matches(*side, c, planes, thickness, supersample, w);
}

Step PipelineSpec::check_step(const std::string& sim, const std::vector<int64_t>& snaps, int64_t n) const {
    std::vector<std::string> argv = {places().repo + "/scripts/run_ps_dtfe.sh", "-s", sim, "-g", std::to_string(grid)};
    const QualityMode m = mode();
    if (m.gpu && *m.gpu) argv.push_back("-m");
    std::vector<int64_t> sn = snaps;
    std::sort(sn.begin(), sn.end());
    for (const auto x : sn) argv.push_back(std::to_string(x));
    Env env;
    const auto cmd = command();
    for (const auto& [k, v] : cmd.second.items()) {
        bool only = false;
        for (const char* o : kPipelineOnlyKeys) only = only || k == o;
        if (!only) env.set(k, v);
    }
    env.set("AUTO_TUNE_REPORT", "1");
    if (!slice) return Step{sim + ": memory check", argv, env, "", ""};
    const std::string pj = plane_json(sim, n), bin = with_suffix(pj, ".bin");
    const auto match = is_file(bin) && is_file(pj) ? plane_matches(sim, n) : std::optional<bool>(false);
    if (is_file(bin) && is_file(pj) && match != std::optional<bool>(false)) {
        env.set("SAMPLE_POINTS", bin);
    } else {
        env.set("LAMINA_AUTO_PTS_N", std::to_string(plane_points(n)));
        env.set("LAMINA_AUTO_PTS_VEL_GRAD", vel_grad ? "1" : "0");
    }
    return Step{sim + ": memory check, slice of " + std::to_string(n) + kSquare, argv, env, "", ""};
}

std::pair<std::vector<int64_t>, int64_t> PipelineSpec::stale(const std::string& sim, int64_t n) const {
    const ToCompute c = to_compute(sim, n);
    return {c.todo, c.total};
}

bool PipelineSpec::counting() const {
    return std::any_of(sims.begin(), sims.end(), [this](const std::string& sim) { return to_compute(sim).asking; });
}

std::vector<int64_t> PipelineSpec::snaps_of(const std::string& sim) const {
    std::vector<int64_t> out;
    for (const auto& [d, f] : combined_files(sim_dir(sim, data_root)))
        if (const int64_t n = std::stoll(f.substr(9, 3)); snapshots.empty() || std::find(snapshots.begin(), snapshots.end(), n) != snapshots.end())
            out.push_back(n);
    return out;
}

RunSpec PipelineSpec::grids_of(const std::string& sim) const {
    RunSpec g;
    static_cast<JobSpec&>(g) = *this;
    g.data_root = data_root, g.sim = sim, g.snapshots = snaps_of(sim);
    g.grid = grid, g.output_prefix = output_prefix, g.scratch_dir = scratch_dir;
    g.start_over = start_over || force, g.plan_only = plan_only;
    return g;
}

ToCompute PipelineSpec::to_compute(const std::string& sim, int64_t n) const {
    if (!slice) return grids_of(sim).to_compute();
    const std::string sp = sim_dir(sim, data_root);
    const std::vector<int64_t> chosen = snaps_of(sim);
    const auto left_out = [&](int64_t snap) { return std::find(chosen.begin(), chosen.end(), snap) == chosen.end(); };
    ToCompute out;
    if (!n && planned()) {
        // each snapshot at the size the plan gives it, the job's own without one
        std::map<int64_t, ToCompute> at_size;
        for (const auto& [d, f] : combined_files(sp)) {
            const int64_t snap = std::stoll(f.substr(9, 3)), at = planned_nu(sim, snap).value_or(nu);
            if (left_out(snap)) continue;
            out.total++;
            if (!at_size.count(at)) at_size[at] = to_compute(sim, at);
            const ToCompute& c = at_size[at];
            if (std::find(c.todo.begin(), c.todo.end(), snap) == c.todo.end()) continue;
            out.todo.push_back(snap);
            if (c.unsure.count(snap)) {
                out.unsure.insert(snap);
                out.asking = out.asking || c.asking;
            }
        }
        return out;
    }
    n = n ? n : nu;
    const std::string pj = plane_json(sim, n), bin = with_suffix(pj, ".bin");
    const bool plane_ok = is_file(bin) && is_file(pj) && plane_matches(sim, n) != std::optional<bool>(false);
    std::optional<int64_t> want_pts;
    if (plane_ok) {
        // planes x nv x nu x K^2 from the sidecar, as run_ps_pipeline.sh counts
        const auto side = read_json(pj);
        bool ok = false;
        if (side && side->is_object()) {
            const auto& o = side->as_object();
            const auto p = side_int(o, "planes", 1), ss = side_int(o, "supersample", 1);
            const json::value* nvv = o.if_contains("nv");
            const json::value* nuv = o.if_contains("nu");
            if (p && ss && nvv && nuv && !nvv->is_null() && !nuv->is_null() && !nvv->is_array() &&
                !nvv->is_object() && !nuv->is_array() && !nuv->is_object()) {
                const auto a = nvv->is_string() ? runlog::py_int_text(std::string_view(nvv->as_string()))
                                                : runlog::py_int(*nvv);
                const auto b = nuv->is_string() ? runlog::py_int_text(std::string_view(nuv->as_string()))
                                                : runlog::py_int(*nuv);
                if (a && b) {
                    want_pts = *p * *a * *b * *ss * *ss;
                    ok = true;
                }
            }
        }
        if (!ok) want_pts = jobs::plane_points(bin);
    }
    std::vector<int64_t> all, kept;
    std::string state;
    for (const auto& [d, f] : combined_files(sp)) {
        const std::string dir = join(sp, d), comb = join(dir, f);
        const int64_t snap = std::stoll(f.substr(9, 3));
        if (left_out(snap)) continue;
        all.push_back(snap);
        const std::string den = join(dir, output_prefix + ".pts_den");
        bool fresh = !force && !start_over && plane_ok && is_file(den);
        if (fresh) {
            const auto td = mtime_of(den), tc = mtime_of(comb), tb = mtime_of(bin);
            fresh = td && tc && tb && *td > std::max(*tc, *tb);
        }
        if (fresh) {
            const auto sz = size_of(den);
            fresh = sz && want_pts && *sz / 8 == *want_pts;
        }
        if (fresh && vel_grad) fresh = is_file(join(dir, output_prefix + ".pts_velGrad"));
        const std::string log = join(dir, output_prefix + ".runlog");
        if (fresh) fresh = !runlog::older_log(log);
        if (!fresh) continue;
        kept.push_back(snap);
        state += output_stamps(dir, output_prefix);
    }
    UpToDate said;
    if (!kept.empty()) {
        const std::string& repo = places().repo;
        for (const auto& p : {bin, pj, join(sp, "combined_ics.hdf5"), join(repo, "lamina"), join(repo, "PS-DTFE")})
            state += file_stamp(p) + ' ';
        said = made_with_settings(*this, sim, n, kept, state);
        if (!said.known) out.unsure.insert(kept.begin(), kept.end());
        out.asking = said.asking;
    }
    for (const auto snap : all)
        if (!said.same.count(snap)) out.todo.push_back(snap);
    out.total = int64_t(all.size());
    return out;
}

// the options of the slice's maps, as the Plots tab keeps those of its set of hi-res slice maps
json::object PipelineSpec::map_options() const {
    json::object o = maps.is_object() ? maps.as_object()
                                      : json::object{{"fields", render_fields}, {"project", render_project}, {"smooth_px", render_smooth},
                                                     {"smooth_deriv", render_smooth_derivatives}, {"fixed_range", render_fixed_range},
                                                     {"force", render_force}};
    if (planes <= 1) o.erase("project");                   // (one plane: nothing to average over)
    return o;
}

// what of the new slice and its maps cannot be made
Problems PipelineSpec::slice_problems() const {
    Problems out;
    if (!(16 <= nu && nu <= 65536))
        out.emplace_back("error", "Pixels per side: 16 to 65536");
    if (axis != "x" && axis != "y" && axis != "z")
        out.emplace_back("error", "Axis: choose x, y or z");
    if (!py_strip(center).empty()) {
        if (!centre_value(center))
            out.emplace_back("error", "Position: a number in Mpc");
    }
    if (!(1 <= planes && planes <= 256)) {
        out.emplace_back("error", "Slab: 1 to 256 planes");
    } else if (planes > 1 && thickness <= 0) {
        out.emplace_back("error", "Slab: give a thickness");
    } else if (1 < planes && planes < kPlaneGhostingMin) {
        out.emplace_back("warning", std::to_string(planes) +
                                        " planes show structures several times: use 1, or at least " +
                                        std::to_string(kPlaneGhostingMin));
    }
    if (!(1 <= supersample && supersample <= 8))
        out.emplace_back("error", "Sub-samples per axis: 1 to 8");
    try {
        (void)window();
    } catch (const std::invalid_argument& e) {
        out.emplace_back("error", e.what());
    }
    if (render) {
        std::vector<std::string> bad;
        const json::object opts = map_options();
        bool below = false;
        for (const auto& kv : opts) {
            if (kv.key() == "fields" && machine::py_str(kv.value()) == kNoneTicked)
                out.emplace_back("hint", "Hi-res slice maps: tick a field on the Plots tab");
            else if (kv.key() == "fields")
                for (const auto& f : words(machine::py_str(kv.value())))
                    if (!one_of(kPointevalFields, f)) bad.push_back(f);
            below = below || (kv.value().is_number() && kv.value().to_number<double>() < 0);
        }
        if (!bad.empty()) out.emplace_back("error", "Maps: unknown field " + joined(bad, ", "));
        if (below) out.emplace_back("error", "Smoothing: 0 pixels or more");
    }
    return out;
}

Problems PipelineSpec::problems() const {
    Problems out = root_problems(data_root);
    if (!out.empty()) return out;
    if (sims.empty()) return {{"hint", simulations(data_root).empty() ? "No simulation in the data folder: get one on the Data tab" : "Tick the simulations to run"}};
    for (const auto& sim : sims)
        if (!is_dir(sim_dir(sim, data_root))) out.push_back(no_sim_problem(sim));
    if (!out.empty()) return out;
    for (auto& p : run_option_problems(*this)) out.push_back(p);
    for (auto& p : advanced_problems(*this)) out.push_back(p);
    if (slice) for (auto& p : slice_problems()) out.push_back(p);
    for (auto& p : smooth_problems(*this, slice)) out.push_back(p);
    for (auto& p : ps_option_problems(*this)) out.push_back(p);
    bool bad_prefix = py_strip(output_prefix).empty();
    for (char c : output_prefix) bad_prefix = bad_prefix || c == '/' || py_space(c);
    if (bad_prefix) out.emplace_back("error", "The output prefix must be one word, without /");
    for (auto& p : scratch_problems(scratch_dir)) out.push_back(p);
    std::vector<std::string> unplanned, replaced, empty, without, unknown, unknown_size;
    std::map<std::vector<int64_t>, std::vector<std::string>> lacks;       // the ticked snapshots that simulations do not have
    std::map<std::string, std::set<int64_t>> set_aside;    // the snapshots that keep values of a slice that is replaced
    const bool plan_holds = planned();
    bool computes = false, waits = false;
    for (const auto& sim : sims) {
        const std::string sp = sim_dir(sim, data_root);
        if (!is_dir(sp)) continue;
        if (combined_files(sp).empty()) empty.push_back(sim);
        else if (const auto has = snaps_of(sim); has.empty()) without.push_back(sim);
        else if (!snapshots.empty()) {
            std::vector<int64_t> not_there;
            for (const auto n : std::set<int64_t>(snapshots.begin(), snapshots.end()))
                if (std::find(has.begin(), has.end(), n) == has.end()) not_there.push_back(n);
            if (!not_there.empty()) lacks[not_there].push_back(sim);
        }
        // the planes this job uses: one of another geometry is made anew, for every snapshot
        std::set<int64_t> sizes;
        const ToCompute c = to_compute(sim);
        bool sized = true;
        for (const auto snap : c.todo) {
            const auto size = planned_nu(sim, snap);
            const bool unsure = c.unsure.count(snap);
            sizes.insert(plan_holds ? size.value_or(nu) : nu);
            if (unsure && c.asking) {
                waits = waits || (adaptive && !(plan_holds && size));
                continue;
            }
            computes = true;
            if (!adaptive || !slice || size) continue;
            if (unsure && plan_holds) sized = false;
            else if (unplanned.empty() || unplanned.back() != sim) unplanned.push_back(sim);
        }
        if (!c.unsure.empty() && !c.asking) (sized ? unknown : unknown_size).push_back(sim);
        for (const auto n : slice ? sizes : std::set<int64_t>())
            if (read_json(plane_json(sim, n)) && plane_matches(sim, n) == std::optional<bool>(false)) {
                if (replaced.empty() || replaced.back() != sim) replaced.push_back(sim);
                for (const auto& [snap, root] : values_of_slice(sp, with_suffix(plane_json(sim, n), ".bin")))
                    if (std::find(c.todo.begin(), c.todo.end(), snap) == c.todo.end()) set_aside[sim].insert(snap);
            }
        for (auto& p : initial_position_problems(sp, c.todo)) out.push_back(p);
        for (auto& p : tng_problems(*this, sp, c.todo, sims.size() > 1)) out.push_back(p);
        for (auto& p : fates_problems(*this, sp, snapshots.empty() ? snaps_of(sim) : snapshots, output_prefix, sims.size() > 1)) out.push_back(p);
    }
    if (!empty.empty())
        out.emplace_back("warning", "No merged snapshots: " + joined(empty, ", ") + (empty.size() > 1 ? " are" : " is") + " left out");
    if (!without.empty())
        out.emplace_back("warning", joined(without, ", ") + (without.size() > 1 ? " have" : " has") + " none of these snapshots: left out");
    for (const auto& [snaps, of] : lacks)
        out.emplace_back("warning", joined(of, ", ") + (of.size() > 1 ? " have" : " has") + " no " + snapshots_text(snaps) + ": left out");
    if (!unknown.empty())
        out.emplace_back("info", "Unknown which snapshots of " + joined(unknown, ", ") + " are up to date: the run checks them");
    if (!unknown_size.empty())
        out.emplace_back("warning", "Unknown which snapshots of " + joined(unknown_size, ", ") +
                                        " are up to date: run Check memory to include them all");
    if (!replaced.empty())
        out.emplace_back("warning", "Replaces the slice of " + joined(replaced, ", ") + ": " + (snapshots.empty() ? "all " : "the ticked ") +
                                        (!snapshots.empty() ? "" : replaced.size() > 1 ? "their " : "its ") + "snapshots run again");
    for (const auto& [sim, snaps] : set_aside)
        out.emplace_back("warning", "The old slice's point values of " + sim + " " + snaps_text({snaps.begin(), snaps.end()}) + " move to .superseded");
    if (!unplanned.empty())
        out.emplace_back("error", "Run Check memory first: no size yet for " + joined(unplanned, ", "));
    else if (adaptive && slice && computes && !plan_holds)
        out.emplace_back("error", "Settings changed: run Check memory again");
    else if (waits)
        out.emplace_back("hint", "Counting the snapshots to compute…");
    for (auto& p : binary_problems("ps", job_precision(*this))) out.push_back(p);
    return out;
}

std::pair<std::vector<std::string>, Env> PipelineSpec::command() const {
    const QualityMode m = mode();
    Env env;
    env.set("LAMINA_DATA_ROOT", data_root);
    env.set("SIMS", joined(sims, " "));
    if (!snapshots.empty()) env.set("SNAPS", numbers_text(snapshots));
    env.set("NU", slice ? std::to_string(nu) : "0");
    if (slice) env.set("AXIS", axis);
    env.set("GRID_SIZE", std::to_string(grid));
    if (slice) {
        env.set("PTS_VEL_GRAD", vel_grad ? "1" : "0");
        env.set("PLANES", std::to_string(planes));
        env.set("SUPERSAMPLE", std::to_string(supersample));
    }
    env.set("SUBSAMPLES", m.deposit != "exact" ? std::to_string(m.nsub) : "");
    env.set("PS_VERTEX_MASS", m.vertex_mass ? "1" : "0");
    env.set("PS_CAUSTICS", caustics ? "1" : "0");
    env.set("PS_CAUSTIC_CUSPS", caustic_cusps ? "1" : "0");
    env.set("FACE_GRADIENT", face_gradient_env(*this));
    env.set("LAMINA_FACE_GRADIENT", "");
    env.set("SCALAR_DATASET", "");
    env.update(ps_exact_env(m.deposit == "exact"));
    env.update(ps_run_env(*this));
    env.update(smooth_env(*this));
    if (slice && planes > 1) env.set("THICKNESS", num(thickness));
    std::optional<std::vector<double>> w;
    try {
        w = window();
    } catch (const std::invalid_argument&) {
        w.reset();
    }
    if (slice && w) {
        std::vector<std::string> t;
        for (const double v : *w) t.push_back(num(v));
        env.set("PLANE_WINDOW", joined(t, " "));
    }
    if (slice && !py_strip(center).empty()) env.set("CENTER", py_strip(center));
    env.update(run_option_env(*this));
    if (fields != kDefaultFields) env.set("FIELDS", joined(fields, " "));
    if (output_prefix != "ps_output") env.set("OUTPUT_PREFIX", output_prefix);
    const int64_t part = job_partition(*this), conc = job_concurrency(*this);
    if (job_precision(*this) == "double") env.set("LAMINA_PRECISION", "double");
    if (part > 0) env.set("PARTITION", std::to_string(part) + " " + std::to_string(part) + " " + std::to_string(part));
    if (conc > 0) env.set("MAX_CONCURRENT", std::to_string(conc));
    if (!scratch_dir.empty()) env.set("SCRATCH_DIR", expanded(scratch_dir));
    if (force) env.set("FORCE", "1");
    if (plan_only) env.set("DRY_RUN", "1");
    env.set("PYTHON", analysis_python());
    return {{places().repo + "/scripts/run_ps_pipeline.sh"}, env};
}

Step PipelineSpec::render_step(const std::string& sim, int64_t n, const std::vector<int64_t>* snaps) const {
    std::vector<std::string> a = {analysis_python(), places().repo + "/python/plot/plot_pointeval.py", "--sims", sim,
                                  "--plane", plane_json(sim, n)};
    std::vector<int64_t> sn = snaps ? *snaps : snapshots.empty() || !is_dir(sim_dir(sim, data_root)) ? snapshots : snaps_of(sim);
    if (!sn.empty()) {
        std::sort(sn.begin(), sn.end());
        a.push_back("--snaps");
        for (const auto x : sn) a.push_back(std::to_string(x));
    }
    if (output_prefix != "ps_output") {
        a.push_back("--prefix");
        a.push_back(output_prefix);
    }
    const auto of_maps = slice_map_args(map_options());
    a.insert(a.end(), of_maps.begin(), of_maps.end());
    if (py_path(figures_root_) != figures_root()) {
        a.push_back("--figures-root");
        a.push_back(figures_root_);
    }
    return Step{sim + ": maps of the " + std::to_string(n) + kSquare + " slice", a,
                plot_env(data_root, sim), "", ""};
}

std::vector<std::pair<int64_t, std::vector<int64_t>>> PipelineSpec::adaptive_groups(const std::string& sim) const {
    std::map<std::string, json::value> items;     // sorted(plan[sim].items()): by the snapshot's key text
    if (plan.is_object())
        if (const json::value* p = plan.as_object().if_contains(sim); p && p->is_object())
            for (const auto& kv : p->as_object()) items.emplace(std::string(kv.key()), kv.value());
    std::map<int64_t, std::vector<int64_t>, std::greater<int64_t>> groups;
    for (const auto& [snap, n] : items) {
        const auto ni = runlog::py_int(n);
        const auto si = runlog::py_int_text(snap);
        if (si && !snapshots.empty() && std::find(snapshots.begin(), snapshots.end(), *si) == snapshots.end()) continue;
        if (ni && si) groups[*ni].push_back(*si);
    }
    return {groups.begin(), groups.end()};
}

std::vector<Step> PipelineSpec::steps() const {
    const json::object of_maps = map_options();
    const json::value* drawn = of_maps.if_contains("fields");
    const bool draws = render && slice && !plan_only && !(drawn && machine::py_str(*drawn) == kNoneTicked);
    // (a simulation that is not on this computer is one of the computer the script goes to)
    const auto merged = [this](const std::string& sim) {
        const std::string sp = sim_dir(sim, data_root);
        return !is_dir(sp) || !snaps_of(sim).empty();
    };
    bool any_plan = false;
    for (const auto& sim : sims)
        if (plan.is_object())
            if (const json::value* p = plan.as_object().if_contains(sim); p && truthy(*p)) any_plan = true;
    if (planned() && any_plan) {
        // one pipeline call per (simulation, plane size), each on its own snapshots, each rendering its own plane; a
        // simulation without a plan has nothing to compute, and its figures of the job's own size
        std::vector<Step> steps;
        for (const auto& sim : sims) {
            const auto groups = adaptive_groups(sim);
            if (groups.empty() && draws && merged(sim)) steps.push_back(render_step(sim, nu, nullptr));
            // (the void fates go through all of a simulation's snapshots: once the last size is done)
            const bool fates = groups.size() > 1 && explore::needs::has(tables, explore::needs::kFates);
            std::vector<std::string> outputs;
            for (const auto& [n, snaps] : groups) {
                auto [argv, env] = command();
                env.set("SIMS", sim);
                env.set("NU", std::to_string(n));
                env.set("SNAPS", numbers_text(snaps));
                if (fates) env.set("EXPLORE_TABLES", explore::needs::without(tables, explore::needs::kFates));
                for (const int64_t k : snaps) outputs.push_back(join(sim_dir(sim, data_root), "snapdir_" + snap3(k)) + "/" + output_prefix);
                Step compute{sim + ": slice of " + std::to_string(n) + kSquare + " and grids, " + snapshots_text(snaps), argv, env, "", ""};
                steps.push_back(compute);
                if (draws) {
                    Step r = render_step(sim, n, &snaps);
                    r.after = compute.label;
                    steps.push_back(r);
                }
            }
            if (fates && !plan_only) {
                std::vector<std::string> a{places().repo + "/lamina", "explore", "tables"};
                a.insert(a.end(), outputs.begin(), outputs.end());
                a.insert(a.end(), {"--root", data_root, "--make", explore::needs::kFates});
                steps.push_back(Step{sim + ": void fates", a, Env{}, "", ""});
            }
        }
        return steps;
    }
    const auto [argv, env] = command();
    Step compute{joined(sims, ", ") + ": " + (slice ? "slice of " + std::to_string(nu) + kSquare + " and grids" : "grids") +
                     (own_snapshots ? ", missing snapshots" : snapshots.empty() ? "" : ", " + snapshots_text(snapshots)), argv, env, "", ""};
    std::vector<Step> steps = {compute};
    if (draws)
        for (const auto& sim : sims) {
            if (!merged(sim)) continue;
            Step r = render_step(sim, nu, nullptr);
            r.after = compute.label;
            steps.push_back(r);
        }
    return steps;
}

std::string PipelineSpec::summary() const {
    const std::string mode_text = run_mode == "balanced" ? "" : ", " + run_mode;
    std::string quality_text = ", " + quality_name(one_of(kQualities, quality) ? quality : kQualityDefault);
    const std::string sep = " \xC2\xB7 ";
    return (slice ? "Grids and hi-res slice" : "Grids") + sep + joined(sims, ", ") +
           (own_snapshots ? sep + "missing snapshots" : snapshots.empty() ? "" : sep + snaps_text(snapshots)) + sep +
           (slice ? std::to_string(nu) + kSquare + sep : "") + "PS-DTFE " + std::to_string(grid) + kCube + quality_text + mode_text +
           (plan_only ? sep + "dry run" : render && slice ? sep + "+ maps" : "");
}

}  // namespace lamina::jobs
