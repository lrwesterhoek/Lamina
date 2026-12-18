// The launcher's Pipeline job (see jobs.h): runspec_pipeline.py's PipelineSpec, and the helpers the Pipeline, Custom
// and Plots jobs share (the figures folder, typed lists, the plane window and sidecar).
#include "../posix_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "jobs.h"
#include "jobs_detail.h"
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
    if (!places().python.empty()) return places().python;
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

std::string py_repr(const std::string& s) {
    const bool dq = s.find('\'') != std::string::npos && s.find('"') == std::string::npos;
    const char quote = dq ? '"' : '\'';
    std::string out(1, quote);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == static_cast<unsigned char>(quote)) out += std::string("\\") + char(quote);
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7f) {
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02x", c);
            out += b;
        }
        else out += char(c);
    }
    return out + quote;
}

std::optional<std::vector<double>> window_values(const std::string& text) {
    const auto parts = words(text);
    if (parts.empty()) return std::nullopt;
    if (parts.size() != 4)
        throw std::invalid_argument("the window needs four numbers: u0 u1 v0 v1 (Mpc; blank = the whole box)");
    std::vector<double> vals;
    for (const auto& p : parts) {
        const auto v = runlog::py_float_text(p);
        if (!v) throw std::invalid_argument("could not convert string to float: " + py_repr(p));
        vals.push_back(*v);
    }
    // min(vals) < 0 as Python's min sees it (a NaN first stays the minimum; later ones never compare smaller)
    double lo = vals[0];
    for (size_t k = 1; k < 4; k++)
        if (vals[k] < lo) lo = vals[k];
    if (lo < 0 || !(vals[1] > vals[0] && vals[3] > vals[2]))
        throw std::invalid_argument("the window needs u1 > u0 and v1 > v0, all >= 0 (Mpc)");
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

// float(text) as Python reads a typed centre: nullopt where it raises
std::optional<double> centre_value(const std::string& text) { return runlog::py_float_text(text); }

}  // namespace

// ------------------------------------------------------------------------------------------------ the Pipeline job
PipelineSpec::PipelineSpec() {
    const char* r = ::Env::value("LAMINA_DATA_ROOT");
    data_root = r ? r : "";
    fields = kDefaultFields;
    figures_root_ = figures_root();
}

void PipelineSpec::normalise() {
    if (quality.empty()) quality = kQualityDefault;
    favor = job_favor(*this);
    advanced = advanced_object(clean_advanced(advanced, advanced_keys()));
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
    str("favor", s.favor);
    str("run_mode", s.run_mode);
    boolean("caustics", s.caustics);
    boolean("caustic_cusps", s.caustic_cusps);
    str("tess_cache", s.tess_cache);
    boolean("keep_tess", s.keep_tess);
    boolean("brick_grids", s.brick_grids);
    boolean("mean_field_grids", s.mean_field_grids);
    str("mean_field_extra", s.mean_field_extra);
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
    // a saved figures folder that is the old default (python/figures, saved verbatim) reads as today's default
    str("figures_root", s.figures_root_);
    if (!s.figures_root_.empty() && py_path(s.figures_root_) == py_path(places().repo + "/python/figures"))
        s.figures_root_ = figures_root();
    boolean("adaptive", s.adaptive);
    if (const json::value* v = d.if_contains("plan")) s.plan = *v;
    str("plan_key", s.plan_key);
    if (const json::value* v = d.if_contains("advanced")) s.advanced = *v;
    s.normalise();
    return s;
}

json::object PipelineSpec::to_dict() const {
    json::array sv;
    for (const auto& x : sims) sv.emplace_back(x);
    json::object d;
    d["data_root"] = data_root;
    d["sims"] = sv;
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
    d["favor"] = favor;
    d["run_mode"] = run_mode;
    d["caustics"] = caustics;
    d["caustic_cusps"] = caustic_cusps;
    d["tess_cache"] = tess_cache;
    if (!keep_tess) d["keep_tess"] = false;     // (written only when off)
    if (!brick_grids) d["brick_grids"] = false;
    if (!mean_field_grids) d["mean_field_grids"] = false;
    if (!mean_field_extra.empty()) d["mean_field_extra"] = mean_field_extra;   // (written only when set)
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
    d["figures_root"] = figures_root_;
    d["adaptive"] = adaptive;
    d["plan"] = plan;
    d["plan_key"] = plan_key;
    const Advanced adv = job_advanced(*this);
    if (!adv.empty()) d["advanced"] = advanced_object(adv);
    return d;
}

std::string PipelineSpec::memory_key() const {
    std::vector<std::string> ignore = {"sims",         "nu",     "force",  "plan_only", "adaptive",  "plan",
                                       "plan_key",     "figures_root", "center", "thickness",
                                       "start_over",   "keep_tess", "brick_grids", "mean_field_grids", "mean_field_extra"};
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
    const std::string pj = plane_json(sim, n), bin = with_suffix(pj, ".bin");
    const auto match = is_file(bin) && is_file(pj) ? plane_matches(sim, n) : std::optional<bool>(false);
    if (is_file(bin) && is_file(pj) && match != std::optional<bool>(false)) {
        env.set("SAMPLE_POINTS", bin);
    } else {
        env.set("LAMINA_AUTO_PTS_N", std::to_string(plane_points(n)));
        env.set("LAMINA_AUTO_PTS_VEL_GRAD", vel_grad ? "1" : "0");
    }
    return Step{"memory check " + sim + " " + std::to_string(n) + "^2", argv, env, "", ""};
}

std::pair<std::vector<int64_t>, int64_t> PipelineSpec::stale(const std::string& sim, int64_t n) const {
    const std::string sp = sim_dir(sim, data_root);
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
    std::vector<int64_t> todo;
    int64_t total = 0;
    for (const auto& [d, f] : combined_files(sp)) {
        const std::string dir = join(sp, d), comb = join(dir, f);
        const int64_t snap = std::stoll(f.substr(9, 3));
        total++;
        const std::string den = join(dir, output_prefix + ".pts_den");
        bool fresh = !force && plane_ok && is_file(den);
        if (fresh) {
            const auto td = mtime_of(den), tc = mtime_of(comb), tb = mtime_of(bin);
            fresh = td && tc && tb && *td > std::max(*tc, *tb);
        }
        if (fresh) {
            const auto sz = size_of(den);
            fresh = sz && want_pts && *sz / 8 == *want_pts;
        }
        if (fresh && vel_grad) fresh = is_file(join(dir, output_prefix + ".pts_velGrad"));
        if (fresh) fresh = !runlog::older_log(join(dir, output_prefix + ".runlog"));
        if (!fresh) todo.push_back(snap);
    }
    return {todo, total};
}

Problems PipelineSpec::problems() const {
    Problems out = root_problems(data_root);
    for (auto& p : run_option_problems(*this)) out.push_back(p);
    for (auto& p : advanced_problems(*this)) out.push_back(p);
    if (root_problems(data_root).empty()) {
        if (sims.empty()) out.emplace_back("error", "no simulations selected");
        for (const auto& sim : sims)
            if (!is_dir(sim_dir(sim, data_root))) out.emplace_back("error", sim + " not found under " + data_root);
    }
    if (!(16 <= nu && nu <= 65536))
        out.emplace_back("error", "image plane of " + std::to_string(nu) + " px is outside 16..65536");
    if (axis != "x" && axis != "y" && axis != "z")
        out.emplace_back("error", "axis must be x, y or z (got " + py_repr(axis) + ")");
    if (!py_strip(center).empty()) {
        if (!centre_value(center))
            out.emplace_back("error", "plane centre must be a number in Mpc (got " + py_repr(center) + ")");
        else
            out.emplace_back("warning", "a centre differing from an existing plane regenerates it, "
                                        "which makes EVERY snapshot of that simulation stale");
    }
    if (!(1 <= planes && planes <= 256)) {
        out.emplace_back("error", "planes across the slab must be 1..256 (got " + std::to_string(planes) + ")");
    } else if (planes > 1 && thickness <= 0) {
        out.emplace_back("error", "a slab of several planes needs a positive thickness (Mpc)");
    } else if (1 < planes && planes < kPlaneGhostingMin) {
        out.emplace_back("warning", std::to_string(planes) +
                                        " planes across the slab: a handful of planes ghosts every inclined "
                                        "structure (one displaced copy per plane); use 1 for a crisp cross-section, "
                                        ">= " + std::to_string(kPlaneGhostingMin) + " for a smooth projection");
    }
    if (!(1 <= supersample && supersample <= 8))
        out.emplace_back("error", "sub-samples per pixel must be 1..8 (got " + std::to_string(supersample) + ")");
    try {
        (void)window();
    } catch (const std::invalid_argument& e) {
        out.emplace_back("error", e.what());
    }
    for (auto& p : ps_option_problems(*this)) out.push_back(p);
    bool bad_prefix = py_strip(output_prefix).empty();
    for (char c : output_prefix) bad_prefix = bad_prefix || c == '/' || py_space(c);
    if (bad_prefix) out.emplace_back("error", "output prefix must be a single word (no spaces or '/')");
    if (render) {
        std::vector<std::string> bad;
        for (const auto& f : words(render_fields))
            if (!one_of(kPointevalFields, f)) bad.push_back(f);
        if (!bad.empty()) {
            std::vector<std::string> all(std::begin(kPointevalFields), std::end(kPointevalFields));
            out.emplace_back("error", "unknown point-evaluated field(s) " + joined(bad, ", ") + "; choose from " +
                                          joined(all, ", "));
        }
        if (render_smooth < 0 || render_smooth_derivatives < 0)
            out.emplace_back("error", "smoothing widths must be >= 0 pixels");
    }
    for (auto& p : scratch_problems(scratch_dir)) out.push_back(p);
    const int64_t pts = plane_points();
    const double pts_gb = double(pts) * 545e-9;
    const double grids = grids_gb(grid, fields, job_precision(*this), 3, face_route_on(*this), stream_twins,
                                  density_weighted);
    if (scratch_dir.empty() && grids + pts_gb > 40) {
        std::string shape = std::to_string(nu) + "^2 image plane";
        if (pts != nu * nu) shape += " (" + fmt("%.0f", double(pts) / 1e6) + "M points)";
        out.emplace_back("warning", "~" + fmt("%.0f", grids) + " GB of grids + ~" + fmt("%.0f", pts_gb) +
                                        " GB for the " + shape +
                                        " will not fit next to the triangulation on 64 GB: set a scratch directory "
                                        "(bit-identical results)");
    }
    if (force) out.emplace_back("warning", "FORCE recomputes every snapshot, including up-to-date ones");
    if (adaptive) {
        std::vector<std::string> unplanned;
        for (const auto& sim : sims) {
            if (!is_dir(sim_dir(sim, data_root))) continue;
            const json::value* p = plan.is_object() ? plan.as_object().if_contains(sim) : nullptr;
            if (!p || !truthy(*p)) unplanned.push_back(sim);
        }
        if (!unplanned.empty())
            out.emplace_back("error", "adaptive plane size: run 'Check memory' first (" + joined(unplanned, ", ") +
                                          " not planned yet)");
        else if (plan_key != memory_key())
            out.emplace_back("error", "adaptive plane size: the settings changed since the memory check; "
                                      "run 'Check memory' again");
    }
    if (!plan_only)
        for (auto& p : busy_problems()) out.push_back(p);
    return out;
}

std::pair<std::vector<std::string>, Env> PipelineSpec::command() const {
    const QualityMode m = mode();
    Env env;
    env.set("LAMINA_DATA_ROOT", data_root);
    env.set("SIMS", joined(sims, " "));
    env.set("NU", std::to_string(nu));
    env.set("AXIS", axis);
    env.set("GRID_SIZE", std::to_string(grid));
    env.set("PTS_VEL_GRAD", vel_grad ? "1" : "0");
    env.set("PLANES", std::to_string(planes));
    env.set("SUPERSAMPLE", std::to_string(supersample));
    env.set("SUBSAMPLES", m.deposit != "exact" ? std::to_string(m.nsub) : "");
    env.set("PS_VERTEX_MASS", m.vertex_mass ? "1" : "0");
    env.set("PS_CAUSTICS", caustics ? "1" : "0");
    env.set("PS_CAUSTIC_CUSPS", caustic_cusps ? "1" : "0");
    env.set("FACE_GRADIENT", face_gradient_env(*this));
    env.set("LAMINA_FACE_GRADIENT", "");
    env.set("SCALAR_DATASET", "");
    env.update(ps_exact_env(m.deposit == "exact"));
    env.update(ps_run_env(*this));
    if (planes > 1) env.set("THICKNESS", num(thickness));
    std::optional<std::vector<double>> w;
    try {
        w = window();
    } catch (const std::invalid_argument&) {
        w.reset();
    }
    if (w) {
        std::vector<std::string> t;
        for (const double v : *w) t.push_back(num(v));
        env.set("PLANE_WINDOW", joined(t, " "));
    }
    if (!py_strip(center).empty()) env.set("CENTER", py_strip(center));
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
    if (snaps && !snaps->empty()) {
        std::vector<int64_t> sn = *snaps;
        std::sort(sn.begin(), sn.end());
        a.push_back("--snaps");
        for (const auto x : sn) a.push_back(std::to_string(x));
    }
    if (output_prefix != "ps_output") {
        a.push_back("--prefix");
        a.push_back(output_prefix);
    }
    const auto maps = words(render_fields);
    if (!maps.empty()) {
        a.push_back("--maps");
        a.insert(a.end(), maps.begin(), maps.end());
    }
    if (render_project == "slab" && planes > 1) {
        a.push_back("--project");
        a.push_back("slab");
    }
    if (render_smooth > 0) {
        a.push_back("--smooth-px");
        a.push_back(g_text(render_smooth));
    }
    if (render_smooth_derivatives != kPointevalDerivativeSmooth) {
        a.push_back("--smooth-derivatives-px");
        a.push_back(g_text(render_smooth_derivatives));
    }
    if (render_fixed_range) a.push_back("--fixed-range");
    if (render_force) a.push_back("--force");
    if (py_path(figures_root_) != figures_root()) {
        a.push_back("--figures-root");
        a.push_back(figures_root_);
    }
    const bool has_snaps = snaps && !snaps->empty();
    return Step{"plot_pointeval.py " + sim + (has_snaps ? " " + std::to_string(n) + "^2" : ""), a,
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
        if (ni && si) groups[*ni].push_back(*si);
    }
    return {groups.begin(), groups.end()};
}

std::vector<Step> PipelineSpec::steps() const {
    bool any_plan = false;
    for (const auto& sim : sims)
        if (plan.is_object())
            if (const json::value* p = plan.as_object().if_contains(sim); p && truthy(*p)) any_plan = true;
    if (adaptive && plan_key == memory_key() && any_plan) {
        // one pipeline call per (simulation, plane size), each on its own snapshots, each rendering its own plane
        std::vector<Step> steps;
        for (const auto& sim : sims) {
            for (const auto& [n, snaps] : adaptive_groups(sim)) {
                auto [argv, env] = command();
                std::vector<std::string> st;
                for (const auto x : snaps) st.push_back(std::to_string(x));
                env.set("SIMS", sim);
                env.set("NU", std::to_string(n));
                env.set("SNAPS", joined(st, " "));
                Step compute{"run_ps_pipeline.sh " + sim + " " + std::to_string(n) + "^2 (" +
                                 std::to_string(snaps.size()) + " snapshots)",
                             argv, env, "", ""};
                steps.push_back(compute);
                if (render && !plan_only) {
                    Step r = render_step(sim, n, &snaps);
                    r.after = compute.label;
                    steps.push_back(r);
                }
            }
        }
        return steps;
    }
    const auto [argv, env] = command();
    Step compute{"run_ps_pipeline.sh " + joined(sims, " "), argv, env, "", ""};
    std::vector<Step> steps = {compute};
    if (render && !plan_only)
        for (const auto& sim : sims) {
            Step r = render_step(sim, nu, nullptr);
            r.after = compute.label;
            steps.push_back(r);
        }
    return steps;
}

std::string PipelineSpec::summary() const {
    const std::string mode_text = run_mode == "balanced" ? "" : ", " + run_mode;
    std::string quality_text = ", " + quality_name(one_of(kQualities, quality) ? quality : kQualityDefault);
    const std::string fav = mode().favor;
    if (!fav.empty()) quality_text += " (" + favor_name(fav) + ")";
    const std::string sep = " \xC2\xB7 ";
    return "Pipeline" + sep + joined(sims, ", ") + sep + "plane " + std::to_string(nu) + kSquare + sep + "grid " +
           std::to_string(grid) + kCube + quality_text + mode_text +
           (plan_only ? sep + "plan only" : render ? sep + "+ figures" : "");
}

}  // namespace lamina::jobs
