// The launcher's Plots job (see jobs.h): runspec_plot.py's PlotSpec, one step per figure-script call, built from the
// figure sets in src/analysis/figure_sets.json (runspec.FIGURE_SETS while the Python launcher lives; the Plots job
// test holds the two equal).
#include "../posix_compat.h"

#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>

#include "jobs.h"
#include "jobs_detail.h"
#include "util.h"
#include "../env_knobs.h"

namespace lamina::jobs {

using namespace detail;
using runlog::py_space;
using runlog::py_strip;

namespace {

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
bool glob_any(const std::string& d, const std::string& prefix, const std::string& suffix) {
    for (const auto& e : list_dir(d))
        if (e.size() >= prefix.size() + suffix.size() && e.compare(0, prefix.size(), prefix) == 0 &&
            e.compare(e.size() - suffix.size(), suffix.size(), suffix) == 0)
            return true;
    return false;
}
std::string joined(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (size_t k = 0; k < v.size(); k++) out += (k ? sep : "") + v[k];
    return out;
}
std::string stem_of(const std::string& p) {
    const std::string n = name_of(p);
    const auto k = n.rfind('.');
    if (k == std::string::npos || k == 0 || k + 1 == n.size()) return n;
    return n.substr(0, k);
}
std::string str(const json::value& v) { return machine::py_str(v); }
double as_float(const json::value& v) { return runlog::py_float(v).value_or(0.0); }
int64_t as_int(const json::value& v) { return runlog::py_int(v).value_or(0); }
bool is_str(const json::value& v, const char* s) { return v.is_string() && v.as_string() == s; }

FigureOpt read_opt(const json::object& o) {
    FigureOpt f;
    f.key = std::string(o.at("key").as_string());
    f.label = std::string(o.at("label").as_string());
    f.kind = std::string(o.at("kind").as_string());
    f.dflt = o.at("default");
    for (const auto& c : o.at("choices").as_array()) f.choices.push_back(machine::py_str(c));
    f.help = std::string(o.at("help").as_string());
    for (const auto& x : o.at("limits").as_array()) f.limits.push_back(runlog::py_float(x).value_or(0.0));
    f.row = std::string(o.at("row").as_string());
    return f;
}

// [kind(w) for w in str(text).replace(',', ' ').split()], nullopt when a word is no number of that kind
std::optional<std::vector<double>> numbers(const json::value& text, bool integer) {
    std::vector<double> out;
    for (const auto& w : words(str(text))) {
        if (integer) {
            const auto i = runlog::py_int_text(w);
            if (!i) return std::nullopt;
            out.push_back(double(*i));
        } else {
            const auto f = runlog::py_float_text(w);
            if (!f) return std::nullopt;
            out.push_back(*f);
        }
    }
    return out;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ the table
bool FigureSet::has_opt(const std::string& k) const {
    return std::any_of(opts.begin(), opts.end(), [&](const FigureOpt& o) { return o.key == k; });
}
const FigureSet* FigureTable::find(const std::string& key) const {
    for (const auto& s : sets)
        if (s.key == key) return &s;
    return nullptr;
}
const json::value& FigureTable::constant(const std::string& name) const {
    static const json::value none;
    const json::value* v = constants.if_contains(name);
    return v ? *v : none;
}

std::string figure_table_path() { return places().repo + "/src/analysis/figure_sets.json"; }

const FigureTable& figure_table() {
    static const FigureTable table = [] {
        FigureTable t;
        std::ifstream f(figure_table_path(), std::ios::binary);
        if (!f) {
            t.error = "cannot read " + figure_table_path();
            return t;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            const json::object root = parse_json(ss.str()).as_object();
            t.constants = root.at("constants").as_object();
            for (const auto& sv : root.at("sets").as_array()) {
                const auto& o = sv.as_object();
                FigureSet s;
                s.key = std::string(o.at("key").as_string());
                s.title = std::string(o.at("title").as_string());
                s.script = std::string(o.at("script").as_string());
                s.per = std::string(o.at("per").as_string());
                s.about = std::string(o.at("about").as_string());
                s.output = std::string(o.at("output").as_string());
                s.common = o.at("common").as_bool();
                for (const auto& ov : o.at("opts").as_array()) s.opts.push_back(read_opt(ov.as_object()));
                t.sets.push_back(std::move(s));
            }
            for (const auto& ov : root.at("void_halo_opts").as_array())
                t.void_halo_opts.push_back(read_opt(ov.as_object()));
        } catch (const std::exception& e) {
            t = FigureTable{};
            t.error = figure_table_path() + ": " + e.what();
        }
        return t;
    }();
    return table;
}

bool is_lamina(const FigureSet& fs) { return fs.script.rfind("lamina ", 0) == 0; }
std::string script_file(const FigureSet& fs) {
    return is_lamina(fs) ? places().repo + "/lamina" : places().repo + "/python/" + fs.script;
}

bool has_outputs(const std::string& snapdir, const std::string& prefix, const std::string& estimator) {
    if (estimator == "ps") return exists(join(snapdir, prefix + ".a_den")) || exists(join(snapdir, prefix + ".den"));
    return exists(join(snapdir, "output.a_den")) || exists(join(snapdir, "output.den")) ||
           glob_any(join(snapdir, "output"), "", ".a_den");
}

bool has_grids(const std::string& snapdir, const std::string& method, const std::string& prefix) {
    const bool ps = has_outputs(snapdir, prefix.empty() ? "ps_output" : prefix, "ps");
    if (method == "ps" || !prefix.empty()) return ps;
    const bool dtfe = has_outputs(snapdir, "", "dtfe");
    return method == "dtfe" ? dtfe : (ps || dtfe);
}

std::vector<std::string> plane_sidecars(const std::string& sim_path) {
    std::vector<std::string> a, b;
    for (const auto& e : list_dir(sim_path)) {
        const bool js = e.size() > 5 && e.compare(e.size() - 5, 5, ".json") == 0;
        if (js && e.rfind("pointeval_plane_", 0) == 0) a.push_back(join(sim_path, e));
        if (js && e.rfind("hires_plane_", 0) == 0) b.push_back(join(sim_path, e));
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// ------------------------------------------------------------------------------------------------ the Plots job
PlotSpec::PlotSpec() {
    const char* r = ::Env::value("LAMINA_DATA_ROOT");
    data_root = r ? r : "";
    figures_root_ = figures_root();
}

PlotSpec PlotSpec::from_dict(const json::object& d) {
    PlotSpec s;
    auto string = [&](const char* k, std::string& out) {
        if (const json::value* v = d.if_contains(k); v && v->is_string()) out = std::string(v->as_string());
    };
    string("data_root", s.data_root);
    string("sim", s.sim);
    if (const json::value* v = d.if_contains("snapshots"); v && v->is_array()) {
        s.snapshots.clear();
        for (const auto& x : v->as_array())
            if (const auto i = runlog::py_int(x)) s.snapshots.push_back(*i);
    }
    s.sets.clear();
    if (const json::value* v = d.if_contains("sets"); v && v->is_array())
        for (const auto& x : v->as_array())
            if (x.is_string() && figure_table().find(std::string(x.as_string())))
                s.sets.emplace_back(x.as_string());
    string("method", s.method);
    string("prefix", s.prefix);
    if (const json::value* v = d.if_contains("smooth"))
        if (const auto f = runlog::py_float(*v)) s.smooth = *f;
    if (const json::value* v = d.if_contains("options")) s.options = *v;
    string("figures_root", s.figures_root_);
    if (!s.figures_root_.empty() && py_path(s.figures_root_) == py_path(places().repo + "/python/figures"))
        s.figures_root_ = figures_root();
    return s;
}

json::object PlotSpec::to_dict() const {
    json::array sn, st;
    for (const auto n : snapshots) sn.emplace_back(n);
    for (const auto& k : sets) st.emplace_back(k);
    return {{"data_root", data_root}, {"sim", sim},         {"snapshots", sn},         {"sets", st},
            {"method", method},       {"prefix", prefix},   {"smooth", smooth},       {"options", options},
            {"figures_root", figures_root_}};
}

json::value PlotSpec::opt(const std::string& set_key, const std::string& key) const {
    if (options.is_object())
        if (const json::value* g = options.as_object().if_contains(set_key); g && g->is_object())
            if (const json::value* v = g->as_object().if_contains(key)) return *v;
    if (const FigureSet* fs = figure_table().find(set_key))
        for (const auto& o : fs->opts)
            if (o.key == key) return o.dflt;
    return nullptr;
}

std::vector<std::string> PlotSpec::common_args() const {
    std::vector<std::string> a;
    if (method != "auto") a.insert(a.end(), {"--estimator", method});
    if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
    if (smooth > 0) a.insert(a.end(), {"--smooth", g_text(smooth)});
    return a;
}

std::string PlotSpec::snap_estimator(int64_t n) const {
    if (method == "ps" || method == "dtfe") return method;
    const std::string sd = join(sim_path(), "snapdir_" + snap3(n));
    if (!prefix.empty() || has_outputs(sd, "ps_output", "ps")) return "ps";
    return has_outputs(sd, "", "dtfe") ? "dtfe" : "ps";
}

std::string PlotSpec::pts_prefix(int64_t n) const {
    if (!prefix.empty()) return prefix;
    if (method == "ps" || method == "dtfe") return method == "ps" ? "ps_output" : "output";
    const std::string sd = join(sim_path(), "snapdir_" + snap3(n));
    for (const char* pre : {"ps_output", "output"})
        if (is_file(join(sd, std::string(pre) + ".pts_den"))) return pre;
    return "ps_output";
}

std::vector<std::string> PlotSpec::void_args(const std::string& key) const {
    const FigureSet* fs = figure_table().find(key);
    std::vector<std::string> a;
    if (!fs) return a;
    if (fs->has_opt("radius") && !is_str(opt(key, "radius"), "r_v")) a.insert(a.end(), {"--radius", str(opt(key, "radius"))});
    if (fs->has_opt("keep_overlaps") && truthy(opt(key, "keep_overlaps"))) a.push_back("--keep-overlaps");
    if (fs->has_opt("smooth_mpc") && as_float(opt(key, "smooth_mpc")) > 0)
        a.insert(a.end(), {"--smooth-mpc", g_text(as_float(opt(key, "smooth_mpc")))});
    return a;
}

std::vector<std::string> PlotSpec::halo_args(const std::string& key) const {
    std::vector<std::string> a;
    for (const auto& o : figure_table().void_halo_opts) {
        if (o.key == "radius" || o.key == "keep_overlaps" || o.key == "smooth_mpc") continue;
        const json::value v = opt(key, o.key);
        std::string flag = "--" + o.key;
        std::replace(flag.begin() + 2, flag.end(), '_', '-');
        if (o.kind == "text") {
            const auto w = words(str(v));
            if (w != words(str(o.dflt))) {
                a.push_back(flag);
                a.insert(a.end(), w.begin(), w.end());
            }
        } else if (o.kind == "float") {
            if (as_float(v) != as_float(o.dflt)) a.insert(a.end(), {flag, g_text(as_float(v))});
        } else if (o.kind == "int") {
            if (as_int(v) != as_int(o.dflt)) a.insert(a.end(), {flag, std::to_string(as_int(v))});
        } else if (str(v) != str(o.dflt)) {
            a.insert(a.end(), {flag, str(v)});
        }
    }
    return a;
}

std::vector<std::string> PlotSpec::set_args(const std::string& key) const {
    std::vector<std::string> a;
    const FigureSet* fs = figure_table().find(key);
    if (!fs) return a;
    for (const auto& o : fs->opts) {
        if (o.key == "radius" || o.key == "keep_overlaps" || o.key == "smooth_mpc") continue;   // void_args
        const json::value v = opt(key, o.key);
        std::string flag = "--" + o.key;
        std::replace(flag.begin() + 2, flag.end(), '_', '-');
        if (o.kind == "text") {
            const auto w = words(str(v));
            if (w != words(str(o.dflt))) {
                a.push_back(flag);
                a.insert(a.end(), w.begin(), w.end());
            }
        } else if (o.kind == "float") {
            if (as_float(v) != as_float(o.dflt)) a.insert(a.end(), {flag, g_text(as_float(v))});
        } else if (o.kind == "int") {
            if (as_int(v) != as_int(o.dflt)) a.insert(a.end(), {flag, std::to_string(as_int(v))});
        } else if (o.kind == "bool") {
            if (truthy(v) != truthy(o.dflt)) a.push_back(flag);
        } else if (str(v) != str(o.dflt)) {
            a.insert(a.end(), {flag, str(v)});
        }
    }
    return a;
}

std::vector<std::string> PlotSpec::script_args(const std::string& key) const {
    const FigureTable& t = figure_table();
    const FigureSet* fs = t.find(key);
    std::vector<std::string> a;
    if (!fs) return a;
    auto num = [&](const char* opt_key, const char* flag, double dflt) {
        const double v = as_float(opt(key, opt_key));
        if (fs->has_opt(opt_key) && v != dflt) a.insert(a.end(), {flag, g_text(v)});
    };
    auto c = [&](const char* name) -> const json::value& { return t.constant(name); };
    if (key == "voidpop") {
        if (str(opt(key, "size_rv")) != str(c("SIZE_FUNCTION_RV")) || !opt(key, "size_rv").is_string())
            if (!(opt(key, "size_rv") == c("SIZE_FUNCTION_RV")))
                a.insert(a.end(), {"--size-rv-definition", str(opt(key, "size_rv"))});
        num("size_smooth", "--size-smooth", as_float(c("SIZE_SMOOTH_CELLS")));
    } else if (key == "voidtrack" || key == "voidfate") {
        if (key == "voidtrack" && !is_str(opt(key, "link"), "trees")) a.insert(a.end(), {"--link", str(opt(key, "link"))});
        if (key == "voidfate" && as_int(opt(key, "ref_snap")) != as_int(c("FATE_REF_SNAP")))
            a.insert(a.end(), {"--ref-snap", std::to_string(as_int(opt(key, "ref_snap")))});
        if (truthy(opt(key, "exclusive"))) a.push_back("--exclusive");
    } else if (key == "voidconv") {
        const auto f = numbers(opt(key, "factors"), true);
        if (f && !f->empty() && *f != *numbers(c("CONV_FACTORS"), true)) {
            a.push_back("--factors");
            for (const double v : *f) a.push_back(std::to_string(int64_t(v)));
        }
        num("match_sigma", "--match-sigma", as_float(c("CONV_MATCH_SIGMA")));
        const auto r = numbers(opt(key, "rv_range"), false);
        if (r && !r->empty() && *r != *numbers(c("CONV_RV_RANGE"), false)) {
            a.push_back("--rv-range");
            for (const double v : *r) a.push_back(g_text(v));
        }
    } else if (key == "voidenv") {
        const json::value& first = c("ENV_CRITERIA").as_array().at(0);
        if (!(opt(key, "criterion") == first)) a.insert(a.end(), {"--criterion", str(opt(key, "criterion"))});
        num("factor", "--factor", as_float(c("ENV_FACTOR")));
        if (!is_str(opt(key, "r_v_definition"), "crossing"))
            a.insert(a.end(), {"--rv-definition", str(opt(key, "r_v_definition"))});
    } else if (key == "voidevol") {
        if (!is_str(opt(key, "rv_definition"), "crossing"))
            a.insert(a.end(), {"--rv-definition", str(opt(key, "rv_definition"))});
    } else if (key == "skeleton") {
        if (as_int(opt(key, "null_draws")) != as_int(c("SKELETON_NULL_DRAWS")))
            a.insert(a.end(), {"--null-draws", std::to_string(as_int(opt(key, "null_draws")))});
        if (as_int(opt(key, "min_component")) > 0)
            a.insert(a.end(), {"--min-component", std::to_string(as_int(opt(key, "min_component")))});
        num("min_component_mass", "--min-component-mass", 0.0);
        num("sheet_min_density", "--sheet-min-density", 0.0);
        if (truthy(opt(key, "all_caustic"))) a.push_back("--all-caustic");
    }
    return a;
}

std::pair<std::optional<std::vector<double>>, std::optional<std::vector<double>>> PlotSpec::fixed_r_smoothings() const {
    return {numbers(opt("voidpop", "fixed_r_smooth"), false), numbers(opt("voidpop", "fixed_r_smooth_mpc"), false)};
}

Step PlotSpec::fixed_r_step(const std::vector<std::string>& base, const Env& env) const {
    const auto [cells, mpc] = fixed_r_smoothings();
    std::vector<std::string> a = base;
    a.insert(a.end(), {"--sim", sim});
    if (method != "auto") a.insert(a.end(), {"--estimator", method});
    if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
    a.push_back("--size-fixed-r");
    const auto dflt = numbers(figure_table().constant("FIXED_R_SMOOTH_CELLS"), false);
    if (cells && !cells->empty() && ((mpc && !mpc->empty()) || *cells != *dflt)) {
        a.push_back("--fixed-r-smooth");
        for (const double v : *cells) a.push_back(g_text(v));
    }
    if (mpc && !mpc->empty()) {
        a.push_back("--fixed-r-smooth-mpc");
        for (const double v : *mpc) a.push_back(g_text(v));
    }
    Env e = env;
    e.set("LAMINA_VOID_GATE", "none");
    return Step{name_of(base[1]) + " size function at fixed R", a, e, "", ""};
}

std::string PlotSpec::text(const std::string& set_key, const std::string& key) const { return py_strip(str(opt(set_key, key))); }

bool PlotSpec::redraws(const std::string& key) const {
    return (key == "voidbasins" || key == "antihalos") && !text(key, "table").empty();
}

std::vector<std::string> PlotSpec::clean_args(const std::string& key, const std::vector<std::string>& snap_words) const {
    std::vector<std::string> a{"--sim", sim};
    auto given = [&](const char* k, const char* flag) {
        if (const std::string v = text(key, k); !v.empty()) a.insert(a.end(), {flag, v});
    };
    if (key == "boxset") {            // (a set's own folder, not a simulation of the data root)
        a.clear();
        given("folder", "--set");
        if (py_path(figures_root_) != figures_root())
            a.insert(a.end(), {"--out", join(join(figures_root_, "box_set"), name_of(py_path(text(key, "folder"))))});
        return a;
    }
    const std::string folder = key == "voidbasins" ? "void_basins" : key == "voidpairs" ? "void_pairs" : "anti_halos";
    if (py_path(figures_root_) != figures_root()) a.insert(a.end(), {"--out", join(join(figures_root_, folder), sim)});
    if (redraws(key)) {
        given("table", "--table");
        return a;
    }
    if (key == "antihalos") {
        given("twin", "--twin");
        given("mirror", "--mirror");
        given("voids", "--voids");
        if (as_int(opt(key, "min_particles")) != 100)
            a.insert(a.end(), {"--min-particles", std::to_string(as_int(opt(key, "min_particles")))});
        return a;
    }
    a.push_back("--snaps");
    a.insert(a.end(), snap_words.begin(), snap_words.end());
    if (method != "auto") a.insert(a.end(), {"--estimator", method});
    if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
    if (as_float(opt(key, "smooth_mpc")) > 0) a.insert(a.end(), {"--smooth-mpc", g_text(as_float(opt(key, "smooth_mpc")))});
    if (key == "voidbasins") {
        if (as_int(opt(key, "ref_snap")) > 0) a.insert(a.end(), {"--ref-snap", std::to_string(as_int(opt(key, "ref_snap")))});
        given("beside", "--beside");
        return a;
    }
    given("other", "--other");
    given("other_prefix", "--other-prefix");
    if (const auto there = words(str(opt(key, "other_snaps"))); !there.empty()) {
        a.push_back("--other-snaps");
        a.insert(a.end(), there.begin(), there.end());
    }
    if (const std::string u = text(key, "label_a"), v = text(key, "label_b"); !u.empty() && !v.empty()) a.insert(a.end(), {"--labels", u, v});
    return a;
}

std::vector<Step> PlotSpec::steps() const {
    const FigureTable& t = figure_table();
    std::vector<Step> out;
    const Env env = plot_env(data_root, sim);
    std::vector<int64_t> snaps = snapshots;
    std::sort(snaps.begin(), snaps.end());
    std::vector<std::string> snap_words;
    for (const auto n : snaps) snap_words.push_back(std::to_string(n));
    const std::string py = analysis_python();
    auto cat = [](std::vector<std::string> a, const std::vector<std::string>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    const std::string nsn = std::to_string(snaps.size()) + " snapshots";
    for (const auto& fs : t.sets) {
        const std::string& key = fs.key;
        if (std::find(sets.begin(), sets.end(), key) == sets.end()) continue;
        const std::string script = script_file(fs);
        const std::vector<std::string> base = {py, script};
        const std::string name = is_lamina(fs) ? fs.script : name_of(fs.script);
        if (key == "fields") {
            std::vector<std::string> extra;
            if (key == "fields" && truthy(opt(key, "pointeval_only"))) extra.push_back("--pointeval-only");
            if (truthy(opt(key, "raw"))) extra.push_back("--raw");
            for (const auto n : snaps)
                out.push_back(Step{name + " snap " + snap3(n),
                                   cat(cat(cat(base, {"--sim", sim, "--snap", std::to_string(n)}), common_args()), extra),
                                   env, "", ""});
        } else if (key == "series") {
            out.push_back(Step{name + " " + nsn,
                               cat(cat(cat(base, {"--sim", sim, "--snaps"}), snap_words), common_args()), env, "", ""});
        } else if (key == "pointeval") {
            auto a = cat(cat(base, {"--sims", sim, "--snaps"}), snap_words);
            if (truthy(opt(key, "plane"))) a.insert(a.end(), {"--plane", str(opt(key, "plane"))});
            if (method != "auto") a.insert(a.end(), {"--estimator", method});
            if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
            const auto maps = words(str(opt(key, "fields")));
            if (!maps.empty()) a = cat(cat(a, {"--maps"}), maps);
            if (!is_str(opt(key, "project"), "plane")) a.insert(a.end(), {"--project", str(opt(key, "project"))});
            if (as_float(opt(key, "smooth_px")) > 0) a.insert(a.end(), {"--smooth-px", g_text(as_float(opt(key, "smooth_px")))});
            if (as_float(opt(key, "smooth_deriv")) != as_float(t.constant("POINTEVAL_DERIV_SMOOTH")))
                a.insert(a.end(), {"--smooth-derivatives-px", g_text(as_float(opt(key, "smooth_deriv")))});
            if (truthy(opt(key, "fixed_range"))) a.push_back("--fixed-range");
            if (truthy(opt(key, "force"))) a.push_back("--force");
            if (py_path(figures_root_) != figures_root()) a.insert(a.end(), {"--figures-root", figures_root_});
            out.push_back(Step{name + " " + nsn, a, env, "", ""});
        } else if (key == "panels") {
            const std::string plane = str(opt(key, "plane"));
            for (const auto n : snaps) {
                const std::string sd = join(sim_path(), "snapdir_" + snap3(n));
                const std::string st = stem_of(plane);
                const std::string png = join(join(join(figures_root_, "pointeval_panels"), sim),
                                             "snap" + snap3(n) + "_" + (st.empty() ? "plane" : st) + ".png");
                auto a = cat(base, {"--root", join(sd, pts_prefix(n)), "--plane", plane, "-o", png});
                const auto panels = words(str(opt(key, "panels")));
                if (!panels.empty() && panels != std::vector<std::string>{"density", "sheet", "streams"})
                    a = cat(cat(a, {"--panels"}), panels);
                if (!is_str(opt(key, "project"), "plane")) a.insert(a.end(), {"--project", str(opt(key, "project"))});
                for (const auto& [ok, flag] : {std::pair<const char*, const char*>{"vmin", "--vmin"}, {"vmax", "--vmax"}})
                    if (as_float(opt(key, ok)) > 0) a.insert(a.end(), {flag, g_text(as_float(opt(key, ok)))});
                if (as_int(opt(key, "dpi")) > 0) a.insert(a.end(), {"--dpi", std::to_string(as_int(opt(key, "dpi")))});
                if (truthy(opt(key, "image"))) a.push_back("--image");
                out.push_back(Step{name + " snap " + snap3(n), a, env, "", ""});
            }
        } else if (key == "voidpop") {
            auto a = cat(cat(base, {"--sim", sim}), common_args());
            if (truthy(opt(key, "panel_selected")) && !snaps.empty()) a = cat(cat(a, {"--panel-snaps"}), snap_words);
            out.push_back(Step{name, cat(cat(a, void_args(key)), script_args(key)), env, "", ""});
            if (truthy(opt(key, "size_fixed_r"))) out.push_back(fixed_r_step(base, env));
        } else if (key == "voidprof" || key == "pk" || key == "skeleton") {
            const bool every = key == "skeleton" && truthy(opt(key, "all_caustic"));
            auto a = cat(base, {"--sim", sim});
            if (!every) a = cat(cat(a, {"--snaps"}), snap_words);
            a = cat(a, common_args());
            if (key == "voidprof" && !is_str(opt(key, "sample"), "resolved")) a.insert(a.end(), {"--sample", str(opt(key, "sample"))});
            if (key == "pk") {
                if (as_int(opt(key, "nbins")) != 40) a.insert(a.end(), {"--n-bins", std::to_string(as_int(opt(key, "nbins")))});
                if (!truthy(opt(key, "ref"))) a.insert(a.end(), {"--ref-snap", "-1"});
            }
            if (key == "skeleton" && truthy(opt(key, "voids"))) a.push_back("--per-void");
            out.push_back(Step{name + (every ? std::string(" every caustic snapshot") : " " + nsn),
                               cat(cat(a, void_args(key)), script_args(key)), env, "", ""});
        } else if (key == "voidtrack") {
            auto a = cat(cat(base, {"--sim", sim, "--start-snap", str(opt(key, "ref"))}), common_args());
            a.insert(a.end(), {"--n-voids", str(opt(key, "n_voids"))});
            out.push_back(Step{name, cat(cat(a, void_args(key)), script_args(key)), env, "", ""});
        } else if (key == "crossbox") {
            std::string sims_text = str(opt(key, "sims"));
            std::replace(sims_text.begin(), sims_text.end(), ',', ' ');
            auto a = cat(cat(base, {"--sims"}), runlog::py_split(sims_text));
            a.insert(a.end(), {"--data-root", data_root});
            if (method != "auto") a.insert(a.end(), {"--estimator", method});
            if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
            if (as_float(opt(key, "smooth_mpc")) != as_float(t.constant("CROSSBOX_SMOOTH_MPC")))
                a.insert(a.end(), {"--smooth-mpc", g_text(as_float(opt(key, "smooth_mpc")))});
            if (runlog::py_split(str(opt(key, "z"))) != std::vector<std::string>{"0", "0.5", "1"})
                a = cat(cat(a, {"--redshifts"}), words(str(opt(key, "z"))));
            if (as_int(opt(key, "n_boot")) > 0) a.insert(a.end(), {"--n-boot", std::to_string(as_int(opt(key, "n_boot")))});
            if (truthy(opt(key, "replot"))) a.push_back("--replot");
            if (py_path(figures_root_) != figures_root()) a.insert(a.end(), {"--out", join(figures_root_, "void_crossbox")});
            out.push_back(Step{name, a, env, "", ""});
        } else if (key == "voidevol" || key == "voidenv" || key == "voidfate" || key == "voidconv") {
            out.push_back(Step{name, cat(cat(cat(base, {"--sim", sim}), common_args()), script_args(key)), env, "", ""});
        } else if (key == "voidbasins" || key == "voidpairs" || key == "antihalos" || key == "boxset") {
            const bool alone = key == "antihalos" || key == "boxset" || redraws(key);
            out.push_back(Step{name + (alone ? "" : " " + nsn), cat(base, clean_args(key, snap_words)), env, "", ""});
        } else if (key == "voidcat") {
            // lamina voids into lamina's cache (void_cache_dir), as the Runs tab's Build void catalogue (the launcher's
            // void_cache.py built the old Python catalogue, which no figure or Explore reads any more)
            for (const auto n : snaps) {
                const std::string sd = join(sim_path(), "snapdir_" + snap3(n));
                std::vector<std::string> a{script_file(fs), "voids"};
                if (!prefix.empty()) a.push_back(join(sd, prefix));
                else a.insert(a.end(), {sd, "--estimator", snap_estimator(n)});
                a.insert(a.end(), {"--cache-dir", void_cache_dir()});
                out.push_back(Step{"void catalogue snap " + snap3(n), a, env, "", ""});
            }
        } else if (key == "halotrack") {
            auto a = cat(cat(base, {"--sim", sim, "--start-snap", str(opt(key, "ref"))}), common_args());
            const auto ids = words(str(opt(key, "subhalos")));
            if (!ids.empty()) a = cat(cat(a, {"--subhalos"}), ids);
            else a.insert(a.end(), {"--n-halos", str(opt(key, "top"))});
            if (!truthy(opt(key, "environment"))) a.push_back("--no-environment");
            if (as_float(opt(key, "min_ratio")) != 0.1) a.insert(a.end(), {"--min-ratio", g_text(as_float(opt(key, "min_ratio")))});
            if (as_int(opt(key, "max_particles")) != 2000000)
                a.insert(a.end(), {"--max-particles", std::to_string(as_int(opt(key, "max_particles")))});
            if (truthy(opt(key, "environment")) && truthy(opt(key, "raw"))) a.push_back("--raw");
            const auto radii = words(str(opt(key, "env_smooth")));     // the additions
            if (!radii.empty()) a = cat(cat(a, {"--env-smooth"}), radii);
            if (as_float(opt(key, "tidal_smooth")) > 0) a.insert(a.end(), {"--tidal-smooth", g_text(as_float(opt(key, "tidal_smooth")))});
            if (truthy(opt(key, "voids"))) a.push_back("--voids");
            if (truthy(opt(key, "shape_iterative"))) a.push_back("--shape-iterative");
            const auto fr = words(str(opt(key, "shape_radii")));       // the evolution
            if (!fr.empty()) {
                a = cat(cat(a, {"--shape-radii"}), fr);
                if (str(opt(key, "shape_region")) != "shell") a.insert(a.end(), {"--shape-region", str(opt(key, "shape_region"))});
            }
            if ((truthy(opt(key, "shape_iterative")) || !fr.empty()) && str(opt(key, "shape_weight")) != "unweighted")
                a.insert(a.end(), {"--shape-weight", str(opt(key, "shape_weight"))});
            if (as_int(opt(key, "images")) > 0) {
                a.insert(a.end(), {"--images", std::to_string(as_int(opt(key, "images")))});
                if (str(opt(key, "image_scale")) != "r200c") a.insert(a.end(), {"--image-scale", str(opt(key, "image_scale"))});
                if (str(opt(key, "animate")) != "none") a.insert(a.end(), {"--animate", str(opt(key, "animate"))});
            }
            if (truthy(opt(key, "tree"))) {
                a.push_back("--tree");
                if (as_float(opt(key, "tree_min_ratio")) != 0.001)
                    a.insert(a.end(), {"--tree-min-ratio", g_text(as_float(opt(key, "tree_min_ratio")))});
            }
            out.push_back(Step{name, a, env, "", ""});
        } else if (key == "voidhalos") {
            auto a = cat(cat(cat(base, {"--sim", sim, "--snaps"}), snap_words), common_args());
            out.push_back(Step{name + " " + nsn, cat(cat(a, void_args(key)), halo_args(key)), env, "", ""});
        } else if (key == "haloassembly" || key == "phasehalos") {
            auto a = cat(cat(cat(base, {"--sim", sim, "--snaps"}), snap_words), common_args());
            out.push_back(Step{name + " " + nsn, cat(cat(a, void_args(key)), set_args(key)), env, "", ""});
        } else if (key == "tidaltorque" || key == "satellites") {
            auto a = cat(cat(base, {"--sim", sim, "--snaps"}), snap_words);
            out.push_back(Step{name + " " + nsn, cat(a, set_args(key)), env, "", ""});
        } else if (key == "core") {
            const std::string mode = str(opt(key, "mode"));
            auto a = cat(base, {mode});
            if ((mode == "all" || mode == "compute" || mode == "export") && !snaps.empty()) {
                a.push_back("--snaps");
                for (const auto n : snaps) a.push_back(snap3(n));
            }
            std::vector<std::string> only;
            std::stringstream ss(str(opt(key, "only")));
            std::string part;
            const std::string text = str(opt(key, "only"));
            size_t i = 0;
            while (i <= text.size()) {
                size_t j = text.find(',', i);
                if (j == std::string::npos) j = text.size();
                const std::string w = py_strip(text.substr(i, j - i));
                if (!w.empty()) only.push_back(w);
                i = j + 1;
            }
            if (!only.empty() && (mode == "all" || mode == "plot")) a = cat(cat(a, {"--only"}), only);
            out.push_back(Step{"analyze.py " + mode, a, env, "", ""});
        }
    }
    return out;
}

Problems PlotSpec::problems() const {
    const FigureTable& t = figure_table();
    Problems out = root_problems(data_root);
    if (out.empty()) {
        if (sim.empty()) out.emplace_back("error", "no simulation selected");
        else if (!is_dir(sim_path())) out.emplace_back("error", sim + " not found under " + data_root);
    }
    if (sets.empty()) out.emplace_back("error", "no figure sets selected");
    if (!out.empty()) return out;
    std::vector<int64_t> snaps = snapshots;
    std::sort(snaps.begin(), snaps.end());
    auto has = [&](const char* k) { return std::find(sets.begin(), sets.end(), k) != sets.end(); };
    auto snap_list = [](const std::vector<int64_t>& v) {
        std::vector<std::string> w;
        for (const auto n : v) w.push_back(snap3(n));
        return joined(w, " ");
    };
    std::vector<std::string> need;
    for (const auto& k : sets) {
        const FigureSet* fs = t.find(k);
        const std::string mode = str(opt(k, "mode"));
        if ((fs->per == "snapshot" || fs->per == "series") && !(k == "core" && (mode == "plot" || mode == "check")) &&
            !(k == "skeleton" && truthy(opt(k, "all_caustic"))) && !redraws(k))
            need.push_back(fs->title);
    }
    if (!need.empty() && snaps.empty())
        out.emplace_back("error", "no snapshots selected (needed by: " + joined(need, ", ") + ")");
    const std::string sp = sim_path();
    std::vector<std::string> absent;
    for (const auto& k : sets) {
        const FigureSet* fs = t.find(k);
        if (!is_file(script_file(*fs))) absent.push_back(is_lamina(*fs) ? "lamina (make lamina)" : name_of(fs->script));
    }
    if (!absent.empty()) out.emplace_back("error", "not in this checkout: " + joined(absent, ", "));
    bool grid_sets = false;
    for (const char* k : {"fields", "series", "voidcat"})
        if (has(k) && !(std::string(k) == "fields" && truthy(opt(k, "pointeval_only")))) grid_sets = true;
    if (grid_sets) {
        std::vector<int64_t> missing;
        for (const auto n : snaps)
            if (!has_grids(join(sp, "snapdir_" + snap3(n)), method, prefix)) missing.push_back(n);
        if (!missing.empty())
            out.emplace_back("warning", "no " + (method == "auto" ? std::string() : method + " ") + "grids for snapshot" +
                                            (missing.size() > 1 ? "s" : "") + " " + snap_list(missing) +
                                            ": those figures will fail");
    }
    if (has("series") && method == "auto") {
        bool any = false;
        for (const auto n : snaps) any = any || has_grids(join(sp, "snapdir_" + snap3(n)), "dtfe", "");
        if (!any)
            out.emplace_back("warning", "the DTFE series plots standard-DTFE grids by default; "
                                        "set the estimator to PS-DTFE to plot those instead");
    }
    for (const char* k : {"pointeval", "panels"}) {
        if (!has(k)) continue;
        const FigureSet* fs = t.find(k);
        std::vector<int64_t> missing;
        std::set<std::string> pre;
        for (const auto n : snaps)
            if (!is_file(join(join(sp, "snapdir_" + snap3(n)), pts_prefix(n) + ".pts_den"))) {
                missing.push_back(n);
                pre.insert(pts_prefix(n));
            }
        if (!missing.empty()) {
            std::vector<std::string> p;
            for (const auto& x : pre) p.push_back(x + ".pts_den");
            out.emplace_back("warning", fs->title + ": no point-evaluated slice (" + joined(p, " or ") + ") for " +
                                            snap_list(missing) + "; run the pipeline or a hi-res slice first");
        }
        const std::string plane = str(opt(k, "plane"));
        if (!plane.empty() && !is_file(plane)) {
            out.emplace_back("error", fs->title + ": plane file not found: " + plane);
        } else if (plane.empty() && std::string(k) == "panels") {
            out.emplace_back("error", "Publication panels: choose the image plane");
        } else if (plane.empty()) {
            std::vector<int64_t> sizes;
            for (const auto& p : plane_sidecars(sp)) {
                const auto dot = p.rfind('.');
                sizes.push_back(jobs::plane_points(p.substr(0, dot) + ".bin"));
            }
            const std::set<int64_t> uniq(sizes.begin(), sizes.end());
            if (uniq.size() != sizes.size())
                out.emplace_back("warning", "Point-evaluated maps: several planes have the same pixel count, "
                                            "so 'auto' may pick the wrong one: choose the plane");
        }
    }
    if (has("halotrack") || has("voidtrack")) {
        bool trees = is_dir(join(sp, "Merger Trees"));
        if (!trees)
            for (const auto& e : list_dir(sp)) trees = trees || e.rfind("trees", 0) == 0;
        if (!trees)
            out.emplace_back("warning", "no merger trees under " + sp +
                                            "; the tracking figures need them (Data tab: merger trees)");
    }
    if (has("satellites") && !is_dir(join(sp, "Merger Trees")) && !is_dir(join(join(join(sp, "postprocessing"), "trees"), "SubLink")))
        out.emplace_back("warning", "no merger trees under " + sp +
                                        "; the satellite figures need them (Data tab: merger trees)");
    if (has("tidaltorque")) {
        bool ics = false;
        for (const char* f : {"combined_ics.hdf5", "ics/combined_ics.hdf5", "ics.hdf5", "snap_ics.hdf5", "ics/ics.hdf5"})
            ics = ics || is_file(join(sp, f));
        if (!ics)
            out.emplace_back("warning", "no initial conditions under " + sp +
                                            "; the tidal-torque figures need them (Data tab: initial conditions)");
    }
    if (has("core")) {
        const std::string mode = str(opt("core", "mode"));
        if (mode == "all" || mode == "compute" || mode == "export") {
            std::vector<int64_t> missing;
            for (const auto n : snaps)
                if (!has_grids(join(sp, "snapdir_" + snap3(n)), "dtfe", "")) missing.push_back(n);
            if (!missing.empty())
                out.emplace_back("warning", "Core analysis set: no standard-DTFE grids for " + snap_list(missing));
        }
    }
    if (smooth < 0) out.emplace_back("error", "smoothing must be >= 0");
    std::vector<std::string> mpc;
    for (const auto& k : sets) {
        const FigureSet* fs = t.find(k);
        if (fs->has_opt("smooth_mpc") && as_float(opt(k, "smooth_mpc")) > 0) mpc.push_back(fs->title);
    }
    if (!mpc.empty() && smooth > 0)
        out.emplace_back("error", "the smoothing is given in cells and in Mpc (" + joined(mpc, ", ") + "): use one");
    if (has("voidtrack") && truthy(opt("voidtrack", "exclusive")) && !is_str(opt("voidtrack", "link"), "particles"))
        out.emplace_back("error", "Void tracking: 'each particle in one void' needs the particle link");
    if (has("voidconv")) {
        const auto f = numbers(opt("voidconv", "factors"), true);
        if (!f || f->empty() || *std::min_element(f->begin(), f->end()) < 2)
            out.emplace_back("error", "Void convergence: the grid factors must be whole numbers of 2 or more");
        const auto r = numbers(opt("voidconv", "rv_range"), false);
        if (!r || r->size() != 2 || !(0 <= (*r)[0] && (*r)[0] < (*r)[1]))
            out.emplace_back("error", "Void convergence: the stack R_v range must be two numbers, low then high");
    }
    if (has("voidbasins") && !redraws("voidbasins")) {
        if (snaps.size() == 1) out.emplace_back("error", "What becomes of the voids: select two or more snapshots");
        const int64_t ref = as_int(opt("voidbasins", "ref_snap"));
        if (ref > 0 && !snaps.empty() && std::find(snaps.begin(), snaps.end(), ref) == snaps.end())
            out.emplace_back("error", "What becomes of the voids: snapshot " + snap3(ref) + " is not selected");
    }
    if (has("voidpairs")) {
        if (text("voidpairs", "other").empty() && text("voidpairs", "other_prefix").empty())
            out.emplace_back("error", "The same voids in two runs: name the second run's simulation or its grid prefix");
        const auto there = numbers(opt("voidpairs", "other_snaps"), true);
        if (!there || (!there->empty() && there->size() != snaps.size()))
            out.emplace_back("error", "The same voids in two runs: the second run needs one snapshot for each selected one");
    }
    if (has("antihalos") && !redraws("antihalos") && text("antihalos", "mirror").empty())
        out.emplace_back("error", "Voids as inverted halos: choose the inverted twin's folder");
    if (has("boxset") && text("boxset", "folder").empty())
        out.emplace_back("error", "Voids of a box set: choose the set's folder");
    if (has("voidpop") && truthy(opt("voidpop", "size_fixed_r"))) {
        const auto [cells, mpcs] = fixed_r_smoothings();
        bool bad = !cells || !mpcs;
        if (!bad)
            for (const auto& v : {*cells, *mpcs})
                for (const double x : v) bad = bad || x <= 0;
        if (bad) out.emplace_back("error", "Void population: the fixed-R smoothings must be positive numbers");
        else if (cells->empty() && mpcs->empty())
            out.emplace_back("error", "Void population: the size function at fixed R needs a smoothing in cells or Mpc");
    }
    if (has("skeleton") && !truthy(opt("skeleton", "all_caustic"))) {
        const std::string cc = (prefix.empty() ? std::string("ps_output") : prefix) + ".causticClass";
        std::vector<int64_t> missing;
        for (const auto n : snaps)
            if (!is_file(join(join(sp, "snapdir_" + snap3(n)), cc))) missing.push_back(n);
        if (!missing.empty())
            out.emplace_back("warning", "Caustic skeleton: no " + cc + " for " + snap_list(missing) +
                                            " (it needs a run with caustics on)");
    }
    if (!prefix.empty()) {
        bool bad = false;
        for (char ch : prefix) bad = bad || ch == '/' || py_space(ch);
        if (bad) out.emplace_back("error", "grid prefix must be a single word (no spaces or '/')");
    }
    return out;
}

std::string PlotSpec::summary() const {
    std::vector<std::string> names;
    for (const auto& k : sets)
        if (const FigureSet* fs = figure_table().find(k)) names.push_back(fs->title);
    const std::string sep = " \xC2\xB7 ";
    return "Plots" + sep + sim + sep + snaps_text(snapshots) + sep + joined(names, ", ");
}

}  // namespace lamina::jobs
