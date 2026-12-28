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
#include "run_layout.h"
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
std::string joined(const std::vector<std::string>& v, const std::string& sep) {      // ("; " between titles, which have commas)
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

// "when": {key: value or [values]}
FigureWhen read_when(const json::object& o) {
    FigureWhen out;
    if (const json::value* w = o.if_contains("when"))
        for (const auto& [key, v] : w->as_object()) {
            if (!v.is_array()) out.emplace_back(std::string(key), v);
            else
                for (const auto& x : v.as_array()) out.emplace_back(std::string(key), x);
        }
    return out;
}

FigureOpt read_opt(const json::object& o) {
    FigureOpt f;
    f.key = std::string(o.at("key").as_string());
    f.label = std::string(o.at("label").as_string());
    f.kind = std::string(o.at("kind").as_string());
    f.dflt = o.at("default");
    for (const auto& c : o.at("choices").as_array()) f.choices.push_back(machine::py_str(c));
    if (const json::value* n = o.if_contains("names"))
        for (const auto& [value, name] : n->as_object()) f.names[std::string(value)] = std::string(name.as_string());
    if (const json::value* n = o.if_contains("tips"))
        for (const auto& [value, tip] : n->as_object()) f.tips[std::string(value)] = std::string(tip.as_string());
    f.help = std::string(o.at("help").as_string());
    if (const json::value* z = o.if_contains("zero")) f.zero = std::string(z->as_string());
    f.outputs = o.contains("outputs") && o.at("outputs").as_bool();
    for (const auto& x : o.at("limits").as_array()) f.limits.push_back(runlog::py_float(x).value_or(0.0));
    f.row = std::string(o.at("row").as_string());
    f.more = o.contains("more") && o.at("more").as_bool();
    f.old = o.contains("old") && o.at("old").as_bool();
    f.when = read_when(o);
    return f;
}

// "needs" and "uses": words, or {"what": word, "when": {...}}
std::vector<FigureUse> read_uses(const json::object& o, const char* key) {
    std::vector<FigureUse> out;
    if (const json::value* v = o.if_contains(key))
        for (const auto& u : v->as_array()) {
            if (u.is_string()) out.push_back({std::string(u.as_string()), {}});
            else out.push_back({std::string(u.as_object().at("what").as_string()), read_when(u.as_object())});
        }
    return out;
}

// the snapshot folders of a simulation, by number
std::vector<int64_t> snapdirs(const std::string& sim_path) {
    std::vector<int64_t> out;
    for (const auto& e : list_dir(sim_path))
        if (e.rfind("snapdir_", 0) == 0)
            if (const auto n = runlog::py_int_text(e.substr(8))) out.push_back(*n);
    std::sort(out.begin(), out.end());
    return out;
}

const char* const kNeeds[] = {"grids", "ps", "hires", "caustics", "halos", "groups", "particles", "trees", "ics"};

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
            t.error = "Cannot read " + figure_table_path();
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
                s.group = std::string(o.at("group").as_string());
                s.title = std::string(o.at("title").as_string());
                s.script = std::string(o.at("script").as_string());
                s.per = std::string(o.at("per").as_string());
                s.about = std::string(o.at("about").as_string());
                s.output = std::string(o.at("output").as_string());
                s.common = o.at("common").as_bool();
                s.old = o.contains("old") && o.at("old").as_bool();
                s.needs = read_uses(o, "needs");
                s.uses = read_uses(o, "uses");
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

std::vector<std::string> output_prefixes(const std::string& sim_path) {
    std::set<std::string> out;
    for (const auto n : snapdirs(sim_path))
        for (const auto& e : list_dir(join(sim_path, "snapdir_" + snap3(n))))
            for (const std::string end : {".a_den", ".den"})
                if (e[0] != '.' && e.size() > end.size() && e.compare(e.size() - end.size(), end.size(), end) == 0) {
                    out.insert(e.substr(0, e.size() - end.size()));
                    break;
                }
    out.erase("ps_output"), out.erase("output");
    return {out.begin(), out.end()};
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
    if (const json::value* v = d.if_contains("smooth_mpc")) s.smooth_mpc = std::max(as_float(*v), 0.0);
    s.smooth_maps_mpc = s.smooth_mpc;                    // (one length for both, before)
    if (const json::value* v = d.if_contains("smooth_maps_mpc")) s.smooth_maps_mpc = std::max(as_float(*v), 0.0);
    if (const json::value* v = d.if_contains("n_boot")) s.n_boot = as_int(*v);
    if (const json::value* v = d.if_contains("min_count")) s.min_count = as_int(*v);
    if (const json::value* v = d.if_contains("seed")) s.seed = as_int(*v);
    if (const json::value* v = d.if_contains("redraw")) s.redraw = truthy(*v);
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
            {"method", method},       {"prefix", prefix},   {"smooth", smooth},       {"smooth_mpc", smooth_mpc},
            {"smooth_maps_mpc", smooth_maps_mpc},
            {"n_boot", n_boot},       {"min_count", min_count}, {"seed", seed},           {"redraw", redraw},
            {"options", options},     {"figures_root", figures_root_}};
}

bool PlotSpec::own(const std::string& set_key, const std::string& key) const {
    if (!options.is_object()) return false;
    const json::value* g = options.as_object().if_contains(set_key);
    return g && g->is_object() && g->as_object().contains(key);
}

json::value PlotSpec::opt(const std::string& set_key, const std::string& key) const {
    if (own(set_key, key)) return options.as_object().at(set_key).as_object().at(key);
    if (key == "smooth_mpc" && smooth_mpc > 0) return smooth_mpc;
    if (key == "n_boot" && n_boot != 200) return n_boot;
    if (key == "min_count" && min_count > 0) return min_count;
    if (key == "seed") return seed;
    if (const FigureSet* fs = figure_table().find(set_key))
        for (const auto& o : fs->opts)
            if (o.key == key) return o.dflt;
    return nullptr;
}

bool PlotSpec::holds(const std::string& set_key, const FigureWhen& when) const {
    const FigureSet* fs = figure_table().find(set_key);
    auto one = [&](const std::string& key, const json::value& want) {
        const json::value v = opt(set_key, key);
        if (fs && !str(want).empty() && std::any_of(fs->opts.begin(), fs->opts.end(), [&](const FigureOpt& o) { return o.key == key && o.kind == "multi"; }))
            return contains(words(str(v)), str(want));
        if (is_str(want, "+")) return truthy(v) && !py_strip(str(v)).empty();
        if (is_str(want, "-")) return !truthy(v) || py_strip(str(v)).empty();
        return want.is_bool() ? truthy(v) == want.as_bool() : str(v) == str(want);
    };
    for (const auto& term : when) {
        bool any = false;
        for (const auto& w : when)
            if (w.first == term.first)
                for (size_t i = 0; i <= w.first.size();) {
                    const size_t j = std::min(w.first.find('|', i), w.first.size());
                    any = any || one(w.first.substr(i, j - i), w.second);
                    i = j + 1;
                }
        if (!any) return false;
    }
    return true;
}

bool PlotSpec::none_ticked(const std::string& set_key, const FigureOpt& o) const {
    return o.kind == "multi" && holds(set_key, o.when) && text(set_key, o.key) == kNoneTicked;
}

std::string PlotSpec::about(const FigureSet& fs) const {
    std::string out = fs.about;
    for (const auto& o : fs.opts)
        if (const auto at = out.find("{" + o.key + "}"); at != std::string::npos) {
            const json::value v = opt(fs.key, o.key);
            out.replace(at, o.key.size() + 2, v.is_number() ? g_text(as_float(v)) : str(v));
        }
    return out;
}

bool PlotSpec::uses(const std::string& what) const {
    if (sets.empty()) return true;
    for (const auto& k : sets)
        if (const FigureSet* fs = figure_table().find(k))
            for (const auto& u : fs->uses)
                if (u.what == what && holds(k, u.when)) return true;
    return false;
}

bool PlotSpec::smooths(bool maps) const {
    PlotSpec of = *this;
    std::erase_if(of.sets, [&](const std::string& k) {
        const FigureSet* fs = figure_table().find(k);
        return !fs || (fs->group == "Maps") != maps;
    });
    return sets.empty() || (!of.sets.empty() && of.uses("smoothing"));
}

std::vector<std::string> slice_map_args(const json::object& options) {
    PlotSpec p;
    p.options = json::object{{"pointeval", options}};
    const auto opt = [&](const char* k) { return p.opt("pointeval", k); };
    std::vector<std::string> a;
    if (const auto maps = words(str(opt("fields"))); !maps.empty()) {
        a.push_back("--maps");
        a.insert(a.end(), maps.begin(), maps.end());
    }
    if (!is_str(opt("project"), "plane")) a.insert(a.end(), {"--project", str(opt("project"))});
    if (as_float(opt("smooth_px")) > 0) a.insert(a.end(), {"--smooth-px", g_text(as_float(opt("smooth_px")))});
    if (as_float(opt("smooth_deriv")) != as_float(figure_table().constant("POINTEVAL_DERIV_SMOOTH")))
        a.insert(a.end(), {"--smooth-derivatives-px", g_text(as_float(opt("smooth_deriv")))});
    if (truthy(opt("fixed_range"))) a.push_back("--fixed-range");
    if (truthy(opt("force"))) a.push_back("--force");
    return a;
}

std::vector<std::string> PlotSpec::common_args(const std::string& key) const {
    std::vector<std::string> a;
    if (method != "auto") a.insert(a.end(), {"--estimator", method});
    if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
    if (smooth > 0) a.insert(a.end(), {"--smooth", g_text(smooth)});
    const FigureSet* fs = figure_table().find(key);
    const double length = fs && fs->group == "Maps" ? smooth_maps_mpc : smooth_mpc;
    if (length > 0 && fs && !fs->has_opt("smooth_mpc") &&
        std::any_of(fs->uses.begin(), fs->uses.end(), [&](const FigureUse& u) { return u.what == "smoothing" && holds(key, u.when); }))
        a.insert(a.end(), {"--smooth-mpc", g_text(length)});
    return a;
}

std::string PlotSpec::snap_estimator(int64_t n) const {
    if (method == "ps" || method == "dtfe") return method;
    const std::string sd = join(sim_path(), "snapdir_" + snap3(n));
    if (!prefix.empty() || has_outputs(sd, "ps_output", "ps")) return "ps";
    return has_outputs(sd, "", "dtfe") ? "dtfe" : "ps";
}

std::string PlotSpec::pts_prefix(int64_t n, const std::string& of_sim) const {
    if (!prefix.empty()) return prefix;
    if (method == "ps" || method == "dtfe") return method == "ps" ? "ps_output" : "output";
    const std::string sd = join(of_sim.empty() ? sim_path() : sim_dir(of_sim, data_root), "snapdir_" + snap3(n));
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
    const bool voids = fs->has_opt("keep_overlaps");      // its radius is the voids' then: void_args
    for (const auto& o : fs->opts) {
        if ((voids && o.key == "radius") || o.key == "keep_overlaps" || o.key == "smooth_mpc") continue;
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
        if (truthy(opt(key, "exclusive")) && (key == "voidfate" || is_str(opt(key, "link"), "particles"))) a.push_back("--exclusive");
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
    return Step{figure_table().find("voidpop")->title + ", fixed R", a, e, "", ""};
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
        return a;
    }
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
    if (const std::string u = text(key, "label_a"), v = text(key, "label_b"); !u.empty() || !v.empty()) a.insert(a.end(), {"--labels", u, v});
    return a;
}

std::string PlotSpec::figures_folder() const {
    return figures_root_.empty() ? figures_root() : py_path(expanded(figures_root_));
}

Env PlotSpec::figure_env(const std::string& of_sim) const {
    Env env = plot_env(data_root, of_sim);
    if (const std::string to = figures_folder(); to != figures_root()) env.set("LAMINA_FIGURES_ROOT", to);
    return env;
}

std::vector<Step> PlotSpec::hires_map_steps(const std::string& key, const std::string& of_sim, const std::vector<int64_t>& snaps,
                                            const std::string& plane) const {
    const FigureTable& t = figure_table();
    const FigureSet* fs = t.find(key);
    std::vector<Step> out;
    if (!fs) return out;
    const Env env = figure_env(of_sim);
    const std::vector<std::string> base = {analysis_python(), script_file(*fs)};
    if (key == "pointeval") {
        auto a = base;
        a.insert(a.end(), {"--sims", of_sim, "--snaps"});
        for (const auto n : snaps) a.push_back(std::to_string(n));
        if (!plane.empty()) a.insert(a.end(), {"--plane", plane});
        if (method != "auto") a.insert(a.end(), {"--estimator", method});
        if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
        const json::value* chosen = options.is_object() ? options.as_object().if_contains(key) : nullptr;
        json::object of_maps = chosen && chosen->is_object() ? chosen->as_object() : json::object();
        if (redraw) of_maps["force"] = true;
        const auto w = slice_map_args(of_maps);
        a.insert(a.end(), w.begin(), w.end());
        out.push_back(Step{fs->title + ", " + std::to_string(snaps.size()) + (snaps.size() == 1 ? " snapshot" : " snapshots"), a, env, "", ""});
        return out;
    }
    const bool image = truthy(opt(key, "image"));
    auto panels = words(str(opt(key, "panels")));
    if (!image) std::erase(panels, "sheet");             // drawn as a PNG of its own only
    const auto every = image ? std::vector<std::string>{"density", "sheet", "streams"} : std::vector<std::string>{"density", "streams"};
    for (const auto n : snaps) {
        const std::string sd = join(sim_dir(of_sim, data_root), "snapdir_" + snap3(n));
        const std::string st = stem_of(plane);
        const std::string png = join(join(join(figures_folder(), "pointeval_panels"), of_sim),
                                     "snap" + snap3(n) + "_" + (st.empty() ? "plane" : st) + ".png");
        auto a = base;
        a.insert(a.end(), {"--root", join(sd, pts_prefix(n, of_sim)), "--plane", plane, "-o", png});
        if (!panels.empty() && panels != every) {
            a.push_back("--panels");
            a.insert(a.end(), panels.begin(), panels.end());
        }
        if (!is_str(opt(key, "project"), "plane")) a.insert(a.end(), {"--project", str(opt(key, "project"))});
        for (const char* end : {"vmin", "vmax"})
            if (as_float(opt(key, end)) > 0) a.insert(a.end(), {std::string("--") + end, g_text(as_float(opt(key, end)))});
        if (as_int(opt(key, "dpi")) > 0) a.insert(a.end(), {"--dpi", std::to_string(as_int(opt(key, "dpi")))});
        if (image) a.push_back("--image");
        out.push_back(Step{fs->title + ", snapshot " + snap3(n), a, env, "", ""});
    }
    return out;
}

std::vector<Step> PlotSpec::steps() const {
    const FigureTable& t = figure_table();
    std::vector<Step> out;
    const Env env = figure_env(sim);
    std::vector<int64_t> snaps = snapshots;
    std::sort(snaps.begin(), snaps.end());
    std::vector<std::string> snap_words;
    for (const auto n : snaps) snap_words.push_back(std::to_string(n));
    const std::string py = analysis_python();
    auto cat = [](std::vector<std::string> a, const std::vector<std::string>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    const std::string nsn = ", " + std::to_string(snaps.size()) + (snaps.size() == 1 ? " snapshot" : " snapshots");
    for (const auto& fs : t.sets) {
        const std::string& key = fs.key;
        if (std::find(sets.begin(), sets.end(), key) == sets.end()) continue;
        if (std::any_of(fs.opts.begin(), fs.opts.end(), [&](const FigureOpt& o) { return none_ticked(key, o); })) continue;
        const std::string script = script_file(fs);
        const std::vector<std::string> base = {py, script};
        const std::string& name = fs.title;
        if (key == "fields") {
            std::vector<std::string> extra;
            if (own(key, "maps")) {
                const auto maps = words(str(opt(key, "maps")));
                extra = cat({"--maps"}, maps.empty() ? fs.opts.at(0).choices : maps);
                if (redraw) extra.push_back("--force");
            } else {                                     // an older job: with the hi-res slice maps
                if (truthy(opt(key, "pointeval_only"))) extra.push_back("--pointeval-only");
                if (truthy(opt(key, "raw"))) extra.push_back("--raw");
            }
            for (const auto n : snaps)
                out.push_back(Step{name + ", snapshot " + snap3(n),
                                   cat(cat(cat(base, {"--sim", sim, "--snap", std::to_string(n)}), common_args(key)), extra),
                                   env, "", ""});
        } else if (key == "series") {
            out.push_back(Step{name + nsn,
                               cat(cat(cat(base, {"--sim", sim, "--snaps"}), snap_words), common_args(key)), env, "", ""});
        } else if (key == "pointeval" || key == "panels") {
            for (auto& st : hires_map_steps(key, sim, snaps, str(opt(key, "plane")))) out.push_back(std::move(st));
        } else if (key == "voidpop") {
            auto a = cat(cat(base, {"--sim", sim}), common_args(key));
            if (truthy(opt(key, "panel_selected")) && !snaps.empty()) a = cat(cat(a, {"--panel-snaps"}), snap_words);
            out.push_back(Step{name, cat(cat(a, void_args(key)), script_args(key)), env, "", ""});
            if (truthy(opt(key, "size_fixed_r"))) out.push_back(fixed_r_step(base, env));
        } else if (key == "voidprof" || key == "pk" || key == "skeleton") {
            const bool every = key == "skeleton" && truthy(opt(key, "all_caustic"));
            auto a = cat(base, {"--sim", sim});
            if (!every) a = cat(cat(a, {"--snaps"}), snap_words);
            a = cat(a, common_args(key));
            if (key == "voidprof" && !is_str(opt(key, "sample"), "resolved")) a.insert(a.end(), {"--sample", str(opt(key, "sample"))});
            if (key == "voidprof")
                if (const auto drawn = words(str(opt(key, "fields"))); !drawn.empty() && drawn != std::vector<std::string>{"density", "v_r", "single"})
                    a = cat(cat(a, {"--fields"}), drawn);
            if (key == "pk") {
                if (as_int(opt(key, "nbins")) != 40) a.insert(a.end(), {"--n-bins", std::to_string(as_int(opt(key, "nbins")))});
                if (!truthy(opt(key, "ref"))) a.insert(a.end(), {"--ref-snap", "-1"});
            }
            if (key == "skeleton" && truthy(opt(key, "voids"))) a.push_back("--per-void");
            out.push_back(Step{name + (every ? std::string(", every snapshot with caustics") : nsn),
                               cat(cat(a, void_args(key)), script_args(key)), env, "", ""});
        } else if (key == "voidtrack") {
            auto a = cat(cat(base, {"--sim", sim, "--start-snap", str(opt(key, "ref"))}), common_args(key));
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
            out.push_back(Step{name, a, env, "", ""});
        } else if (key == "voidevol" || key == "voidenv" || key == "voidfate" || key == "voidconv") {
            out.push_back(Step{name, cat(cat(cat(base, {"--sim", sim}), common_args(key)), script_args(key)), env, "", ""});
        } else if (key == "voidtree") {
            for (const auto n : snaps) {
                auto a = cat(base, {"--sim", sim, "--snap", std::to_string(n)});
                if (method != "auto") a.insert(a.end(), {"--estimator", method});
                if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
                if (as_float(opt(key, "smooth_mpc")) > 0) a.insert(a.end(), {"--smooth-mpc", g_text(as_float(opt(key, "smooth_mpc")))});
                out.push_back(Step{name + " snap " + snap3(n), a, env, "", ""});
            }
        } else if (key == "voidbasins" || key == "voidpairs" || key == "antihalos" || key == "boxset") {
            const bool alone = key == "antihalos" || key == "boxset" || redraws(key);
            out.push_back(Step{name + (alone ? "" : nsn), cat(base, clean_args(key, snap_words)), env, "", ""});
        } else if (key == "voidcat") {
            // lamina voids into lamina's cache (void_cache_dir), as the Runs tab's Make missing files… (the launcher's
            // void_cache.py built the old Python catalogue, which no figure or Explore reads any more)
            for (const auto n : snaps) {
                const std::string sd = join(sim_path(), "snapdir_" + snap3(n));
                std::vector<std::string> a{script_file(fs), "voids"};
                if (!prefix.empty()) a.push_back(join(sd, prefix));
                else a.insert(a.end(), {sd, "--estimator", snap_estimator(n)});
                a.insert(a.end(), {"--cache-dir", void_cache_dir()});
                out.push_back(Step{name + ", snapshot " + snap3(n), a, env, "", ""});
            }
        } else if (key == "halotrack") {
            auto a = cat(cat(base, {"--sim", sim, "--start-snap", str(opt(key, "ref"))}), common_args(key));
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
            auto a = cat(cat(cat(base, {"--sim", sim, "--snaps"}), snap_words), common_args(key));
            out.push_back(Step{name + nsn, cat(cat(a, void_args(key)), halo_args(key)), env, "", ""});
        } else if (key == "haloassembly" || key == "phasehalos") {
            auto a = cat(cat(cat(base, {"--sim", sim, "--snaps"}), snap_words), common_args(key));
            out.push_back(Step{name + nsn, cat(cat(a, void_args(key)), set_args(key)), env, "", ""});
        } else if (key == "tidaltorque" || key == "satellites") {
            auto a = cat(cat(base, {"--sim", sim, "--snaps"}), snap_words);
            out.push_back(Step{name + nsn, cat(a, set_args(key)), env, "", ""});
        } else if (key == "nexus") {
            for (const auto n : snaps) {
                auto a = cat(base, {"--sim", sim, "--snap", std::to_string(n)});
                if (method != "auto") a.insert(a.end(), {"--estimator", method});
                if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
                out.push_back(Step{name + ", snapshot " + snap3(n), cat(a, set_args(key)), env, "", ""});
            }
        } else if (key == "core") {
            const std::string mode = str(opt(key, "mode"));
            auto a = cat(base, {mode});
            if (!snaps.empty()) {
                a.push_back("--snaps");
                for (const auto n : snaps) a.push_back(snap3(n));
            }
            if (method != "auto") a.insert(a.end(), {"--estimator", method});
            if (!prefix.empty()) a.insert(a.end(), {"--prefix", prefix});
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
            const auto& names = fs.opts.at(0).names;
            out.push_back(Step{name + ": " + (names.count(mode) ? names.at(mode) : mode), a, env, "", ""});
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ what a set needs
bool PlotSpec::met(const std::string& need, std::optional<int64_t> snap) const {
    const std::string sp = sim_path();
    auto trees = [&] {
        for (const std::string& d : {join(sp, "Merger Trees"), join(join(join(sp, "postprocessing"), "trees"), "SubLink")})
            if (is_file(join(d, "combined_tree_extended.hdf5")) || glob_any(d, "tree_extended.", ".hdf5")) return true;
        return false;
    };
    if (need == "trees") return trees();
    if (need == "ics") return !runs::ics_file(sp).empty();
    if (!snap) {
        const auto all = snapdirs(sp);
        return std::any_of(all.begin(), all.end(), [&](int64_t n) { return met(need, n); });
    }
    const std::string s3 = snap3(*snap), sd = join(sp, "snapdir_" + s3), gd = join(sp, "groups_" + s3);
    if (need == "grids") return has_grids(sd, method, prefix);
    if (need == "ps") return has_grids(sd, "ps", prefix);
    if (need == "hires") return is_file(join(sd, pts_prefix(*snap) + ".pts_den"));
    if (need == "caustics") return is_file(join(sd, (prefix.empty() ? std::string("ps_output") : prefix) + ".causticClass"));
    if (need == "particles") return is_file(join(sd, "combined_" + s3 + ".hdf5")) || glob_any(sd, "snap_" + s3 + ".", ".hdf5");
    const bool groups = is_file(join(gd, "combined_fof_subhalo_tab_" + s3 + ".hdf5")) || glob_any(gd, "fof_subhalo_tab_" + s3 + ".", ".hdf5");
    return groups || (need == "halos" && trees());
}

bool PlotSpec::will(const std::string& need, std::optional<int64_t> snap) const {
    const std::string sp = sim_path(), root = prefix.empty() ? "ps_output" : prefix;
    for (const auto& c : coming) {
        if (c.sim_path != sp || !c.what.count(need) || (snap && !c.has(*snap))) continue;
        const bool either = need == "grids" || need == "hires";                    // (of PS-DTFE or standard DTFE)
        if (either && c.method != "ps" ? method != "ps" && prefix.empty()
            : either || need == "ps" || need == "caustics" ? c.prefix == root && !(either && method == "dtfe") : true)
            return true;
    }
    return met(need, snap);
}

std::set<std::string> PlotSpec::on_disk() const {
    std::set<std::string> out;
    if (!sim.empty() && root_ok(data_root))
        for (const char* what : kNeeds)
            if (met(what, std::nullopt)) out.insert(what);
    return out;
}

std::set<std::string> PlotSpec::map_fields() const {
    std::set<std::string> out;
    const std::string sp = sim_path();
    for (const auto n : snapshots.empty() ? snapdirs(sp) : snapshots) {
        const std::string sd = join(sp, "snapdir_" + snap3(n));
        if (!has_grids(sd, method, prefix)) continue;
        const bool ps = snap_estimator(n) == "ps";
        const std::string root = join(sd, !prefix.empty() ? prefix : ps ? "ps_output" : "output");
        auto have = [&](const char* suffix) { return exists(root + ".a_" + suffix) || exists(root + "." + suffix); };
        const bool vel = have("vel");
        for (const char* k : {"velocity", "speed"})
            if (vel) out.insert(k);
        if (have("den")) out.insert("density");
        if ((ps && vel) || have("velDiv")) out.insert("divergence");          // (of the mean velocity)
        if ((ps && vel) || have("velShear")) out.insert("shear");
        if (ps && have("streams")) out.insert("streams");
        if (ps && have("velDisp")) out.insert("dispersion");
        if (ps && have("velDispTensor")) out.insert("dispersion_tensor");
    }
    return out;
}

bool PlotSpec::grids_coming() const {
    if (coming.empty()) return false;
    const std::string sp = sim_path();
    return std::any_of(snapshots.begin(), snapshots.end(), [&](int64_t n) {
        return std::any_of(coming.begin(), coming.end(), [&](const Coming& c) { return c.sim_path == sp && c.what.count("grids") && c.has(n); });
    });
}

std::string PlotSpec::cannot(const FigureSet& fs, const std::set<std::string>& there) const {
    for (const auto& u : fs.needs) {
        if (there.count(u.what) || !holds(fs.key, u.when)) continue;
        if (u.what == "grids") return method == "ps" ? "no PS-DTFE grids yet" : method == "dtfe" ? "no standard DTFE grids yet" : "no grids yet";
        if (u.what == "ps") return "no PS-DTFE grids yet";
        if (u.what == "hires") return "no hi-res slice yet";
        if (u.what == "caustics") return "no run with caustics yet";
        if (u.what == "trees") return "no merger trees";
        if (u.what == "ics") return "no initial conditions";
        return u.what == "particles" ? "no particles" : "no group catalogue";
    }
    return "";
}

void PlotSpec::needs_problems(Problems& out) const {
    const FigureTable& t = figure_table();
    std::vector<int64_t> snaps = snapshots;
    std::sort(snaps.begin(), snaps.end());
    auto many = [](const std::vector<int64_t>& v) { return v.size() > 1; };
    auto list = [](const std::vector<int64_t>& v) {
        std::vector<std::string> w;
        for (const auto n : v) w.push_back(snap3(n));
        return joined(w, " ");
    };
    const std::string kind = method == "ps" ? "PS-DTFE " : method == "dtfe" ? "standard DTFE " : "";
    for (const std::string what : kNeeds) {
        std::vector<std::string> ticked, whole;                     // the sets that take the ticked snapshots, and those that take all
        for (const auto& fs : t.sets) {
            if (std::find(sets.begin(), sets.end(), fs.key) == sets.end()) continue;
            const bool of = std::any_of(fs.uses.begin(), fs.uses.end(), [&](const FigureUse& u) { return u.what == "snapshots" && holds(fs.key, u.when); });
            for (const auto& u : fs.needs)
                if (auto& to = of ? ticked : whole; u.what == what && holds(fs.key, u.when) && (to.empty() || to.back() != fs.title)) to.push_back(fs.title);
        }
        if (what == "trees" || what == "ics") {
            ticked.insert(ticked.end(), whole.begin(), whole.end());
            if (!ticked.empty() && !will(what, std::nullopt))
                out.emplace_back("warning", joined(ticked, "; ") + (what == "trees" ? ": merger trees" : ": initial conditions") + " missing, see the Data tab");
            continue;
        }
        std::vector<int64_t> missing;
        if (!ticked.empty())
            for (const auto n : snaps)
                if (!will(what, n)) missing.push_back(n);
        if (!missing.empty()) {
            const std::string these = list(missing), sets_ = joined(ticked, "; ");
            if (what == "grids")
                out.emplace_back("warning", (kind.empty() ? "No grids for " : "No " + kind + "grids for ") + these + ": run " + (many(missing) ? "these" : "it") +
                                                " first or untick " + (many(missing) ? "them" : "it"));
            else if (what == "ps") out.emplace_back("warning", sets_ + ": no PS-DTFE grids for " + these);
            else if (what == "hires") out.emplace_back("warning", sets_ + ": make a hi-res slice of " + these + " first");
            else if (what == "caustics") out.emplace_back("warning", sets_ + ": run " + these + " with caustics first");
            else out.emplace_back("warning", sets_ + (what == "particles" ? ": no particles for " : ": no group catalogue for ") + these + ", see the Data tab");
        }
        if (!whole.empty() && !will(what, std::nullopt)) {
            const std::string sets_ = joined(whole, "; ");
            if (what == "grids") out.emplace_back("warning", sets_ + ": no " + kind + "grids yet");
            else out.emplace_back("warning", sets_ + (what == "particles" ? ": particles" : ": group catalogues") + " missing, see the Data tab");
        }
    }
    if (std::find(sets.begin(), sets.end(), "fields") != sets.end() && own("fields", "maps")) {
        const auto there = grids_coming() || none_ticked("fields", t.find("fields")->opts.at(0)) ? std::set<std::string>() : map_fields();
        const auto maps = words(str(opt("fields", "maps")));
        if (!there.empty() && !maps.empty() && std::none_of(maps.begin(), maps.end(), [&](const std::string& m) { return there.count(m) > 0; }))
            out.emplace_back("later", t.find("fields")->title + ": no grid of the ticked fields");
    }
    if (std::find(sets.begin(), sets.end(), "crossbox") != sets.end()) {
        std::vector<std::string> without;
        for (const auto& name : words(str(opt("crossbox", "sims")))) {
            PlotSpec there = *this;
            there.sim = name;
            if (is_dir(there.sim_path()) && !there.will("grids", std::nullopt)) without.push_back(name);
        }
        if (!without.empty()) out.emplace_back("warning", t.find("crossbox")->title + ": no " + kind + "grids for " + joined(without, ", "));
    }
}

// the simulations, folders, files and snapshots chosen in the sets' options that are not there
void PlotSpec::choice_problems(Problems& out) const {
    for (const auto& fs : figure_table().sets) {
        if (std::find(sets.begin(), sets.end(), fs.key) == sets.end()) continue;
        for (const auto& o : fs.opts) {
            if (!holds(fs.key, o.when)) continue;
            const std::string v = text(fs.key, o.key);
            auto sim_there = [&](const std::string& name) { return is_dir(sim_dir(name, data_root)); };
            if (o.kind == "snapshot") {
                const int64_t n = as_int(opt(fs.key, o.key));
                if (n > 0 && !is_dir(join(sim_path(), "snapdir_" + snap3(n)))) out.emplace_back("warning", fs.title + ": no snapshot " + snap3(n));
            } else if (o.kind == "sims") {
                if (opt(fs.key, o.key) == o.dflt) continue;        // (an older job on its defaults: those that are there)
                std::vector<std::string> gone;
                const auto names = words(v);
                for (const auto& name : names)
                    if (!sim_there(name)) gone.push_back(name);
                if (names.empty()) out.emplace_back("hint", fs.title + ": tick the simulations");
                if (!gone.empty()) out.emplace_back("later", fs.title + ": " + joined(gone, ", ") + " not found");
            } else if (!v.empty() && ((o.kind == "simulation" && !sim_there(v)) || (o.kind == "file" && !is_file(expanded(v))) ||
                                      ((o.kind == "run" || o.kind == "box_set") && !exists(expanded(v)) && !sim_there(v)))) {
                out.emplace_back("later", fs.title + ": " + (o.kind == "simulation" ? v : name_of(v)) + " not found");
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ an older job
void PlotSpec::renew(double cell, double cell_512) {
    if (figure_table().sets.empty()) return;              // (a program folder without the table)
    if (!options.is_object()) options = json::object();
    auto has = [&](const char* k) { return std::find(sets.begin(), sets.end(), k) != sets.end(); };
    auto put = [&](const char* k) {
        if (!has(k)) sets.emplace_back(k);
    };
    // the two sets of field maps are one, whose hi-res maps are a set of their own
    if (!own("fields", "maps")) {
        std::string maps = has("fields") || !has("series") ? str(opt("fields", "maps")) : "";
        if (has("series")) {
            for (const char* m : {"density", "velocity", "divergence", "shear"})
                if (const auto have = words(maps); std::find(have.begin(), have.end(), m) == have.end()) maps += (maps.empty() ? "" : ",") + std::string(m);
            if (sets.size() == 1 && method == "auto") method = "dtfe";
        }
        if (has("fields") && truthy(opt("fields", "pointeval_only"))) {
            if (!has("series")) std::erase(sets, "fields");
            put("pointeval");
        }
        if (has("series")) put("fields");
        json::value& g = options.as_object()["fields"];
        if (!g.is_object()) g = json::object();
        g.as_object()["maps"] = maps;
    }
    std::erase_if(sets, [](const std::string& k) {
        const FigureSet* fs = figure_table().find(k);
        return !fs || fs->old;
    });
    // the ticked sets' own smoothing and statistics: the first one that is not the usual
    for (const auto& k : sets) {
        const FigureSet* fs = figure_table().find(k);
        for (const auto& o : fs->opts) {
            if (!own(k, o.key) || opt(k, o.key) == o.dflt) continue;
            const json::value v = opt(k, o.key);
            if (o.key == "smooth_mpc" && smooth_mpc <= 0) smooth_mpc = std::max(as_float(v), 0.0);
            if (o.key == "n_boot" && n_boot == 200) n_boot = as_int(v);
            if (o.key == "min_count" && min_count == 0) min_count = as_int(v);
            if (o.key == "seed" && seed == 0) seed = as_int(v);
        }
    }
    json::object& all = options.as_object();
    for (auto& [k, g] : all)
        if (g.is_object())
            for (const char* o : {"smooth_mpc", "n_boot", "min_count", "seed", "force", "raw", "pointeval_only"}) g.as_object().erase(o);
    if (smooth > 0) {                                     // (kept in cells until those of the ticked sets have a size, or a length is given)
        const bool voids = std::any_of(sets.begin(), sets.end(), [](const std::string& k) {
            const auto& u = figure_table().find(k)->uses;
            return k != "fields" && std::any_of(u.begin(), u.end(), [](const FigureUse& x) { return x.what == "smoothing"; });
        });
        const bool given = smooth_mpc > 0 || smooth_maps_mpc > 0;
        const auto length = [&](double now, double size) { return now > 0 ? now : std::round(smooth * size * 1e4) / 1e4; };
        const double of_maps = length(smooth_maps_mpc, cell), of_voids = length(smooth_mpc, cell_512);
        if (given || ((of_voids > 0 || !voids) && (of_maps > 0 || (voids && !has("fields"))))) {
            smooth_maps_mpc = of_maps > 0 || given ? of_maps : of_voids;
            smooth_mpc = of_voids > 0 || given ? of_voids : of_maps;
            smooth = 0;
        }
    }
}

Problems PlotSpec::problems() const {
    const FigureTable& t = figure_table();
    Problems out = sim_problems(data_root, sim);
    if (!out.empty()) return out;
    if (sets.empty()) return {{"hint", "Tick the figure sets to draw"}};
    std::vector<int64_t> snaps = snapshots;
    std::sort(snaps.begin(), snaps.end());
    auto has = [&](const char* k) { return std::find(sets.begin(), sets.end(), k) != sets.end(); };
    auto title = [&](const char* k) { return t.find(k)->title; };
    std::vector<std::string> need, absent;
    for (const auto& fs : t.sets) {
        if (!has(fs.key.c_str())) continue;
        const auto takes = [&](const FigureUse& u) { return u.what == "snapshots" && holds(fs.key, u.when); };
        if (const std::string mode = text("core", "mode"); fs.key == "core" && (mode == "plot" || mode == "check")) {
            if (snaps.empty()) out.emplace_back("warning", fs.title + ": no snapshot ticked, every one is taken");
        } else if (fs.per != "sim" && std::any_of(fs.uses.begin(), fs.uses.end(), takes)) need.push_back(fs.title);
        if (!is_file(script_file(fs))) absent.push_back(fs.title);
    }
    if (!need.empty() && snaps.empty()) out.emplace_back("hint", "Tick the snapshots (for " + joined(need, "; ") + ")");
    const std::string sp = sim_path();
    if (!absent.empty()) out.emplace_back("error", joined(absent, "; ") + ": not installed, untick " + (absent.size() > 1 ? "them" : "it"));
    needs_problems(out);
    choice_problems(out);
    for (const auto& fs : t.sets)
        if (has(fs.key.c_str()))
            for (const auto& o : fs.opts)
                if (none_ticked(fs.key, o))
                    out.emplace_back("hint", fs.title + ": tick a " + (o.key == "only" ? "figure" : o.key == "panels" ? "panel" : "field"));
    for (const char* k : {"pointeval", "panels"}) {
        if (!has(k)) continue;
        const FigureSet* fs = t.find(k);
        const std::string plane = str(opt(k, "plane"));
        if (!plane.empty() && !is_file(plane)) {
            out.emplace_back("error", fs->title + ": slice file not found: " + plane);
        } else if (plane.empty() && std::string(k) == "panels") {
            out.emplace_back("error", fs->title + ": choose the slice");
        } else if (plane.empty()) {
            std::vector<int64_t> sizes;
            for (const auto& p : plane_sidecars(sp)) {
                const auto dot = p.rfind('.');
                sizes.push_back(jobs::plane_points(p.substr(0, dot) + ".bin"));
            }
            const std::set<int64_t> uniq(sizes.begin(), sizes.end());
            if (uniq.size() != sizes.size()) out.emplace_back("warning", fs->title + ": several slices fit, choose one");
        }
    }
    if (smooth < 0) out.emplace_back("error", "Smoothing below 0: choose 0 or more");
    std::vector<std::string> mpc;
    for (const auto& k : sets) {
        const FigureSet* fs = t.find(k);
        if (k == "crossbox") continue;            // always in Mpc, and never this tab's cells
        if (fs->has_opt("smooth_mpc") && as_float(opt(k, "smooth_mpc")) > 0) mpc.push_back(fs->title);
    }
    if (!mpc.empty() && smooth > 0)
        out.emplace_back("error", "Smoothing set in cells and in Mpc (" + joined(mpc, "; ") + "): use one");
    if (has("voidconv")) {
        const auto f = numbers(opt("voidconv", "factors"), true);
        if (!f || f->empty() || *std::min_element(f->begin(), f->end()) < 2)
            out.emplace_back("error", title("voidconv") + ": grid factors are whole numbers from 2 up");
        const auto r = numbers(opt("voidconv", "rv_range"), false);
        if (!r || r->size() != 2 || !(0 <= (*r)[0] && (*r)[0] < (*r)[1]))
            out.emplace_back("error", title("voidconv") + ": stack R_v needs two numbers, low then high");
    }
    if (has("voidbasins") && !redraws("voidbasins")) {
        if (snaps.size() == 1) out.emplace_back("error", title("voidbasins") + ": tick two or more snapshots");
        const int64_t ref = as_int(opt("voidbasins", "ref_snap"));
        if (ref > 0 && !snaps.empty() && std::find(snaps.begin(), snaps.end(), ref) == snaps.end())
            out.emplace_back("error", title("voidbasins") + ": tick snapshot " + snap3(ref) + " too");
    }
    if (has("voidpairs")) {
        if (text("voidpairs", "other").empty() && text("voidpairs", "other_prefix").empty())
            out.emplace_back("error", title("voidpairs") + ": fill in the second run or its output prefix");
        const auto there = numbers(opt("voidpairs", "other_snaps"), true);
        if (!there || (!there->empty() && there->size() != snaps.size()))
            out.emplace_back("error", title("voidpairs") + ": give one snapshot of the second run per ticked one");
    }
    if (has("antihalos") && !redraws("antihalos") && text("antihalos", "mirror").empty())
        out.emplace_back("error", title("antihalos") + ": choose the inverted twin's folder");
    if (has("boxset") && text("boxset", "folder").empty())
        out.emplace_back("error", title("boxset") + ": choose the set's folder");
    if (has("voidpop") && truthy(opt("voidpop", "size_fixed_r"))) {
        const auto [cells, mpcs] = fixed_r_smoothings();
        bool bad = !cells || !mpcs;
        if (!bad)
            for (const auto& v : {*cells, *mpcs})
                for (const double x : v) bad = bad || x <= 0;
        if (bad) out.emplace_back("error", title("voidpop") + ": the fixed-R smoothings must be above 0");
        else if (cells->empty() && mpcs->empty())
            out.emplace_back("error", title("voidpop") + ": fixed R needs a smoothing");
    }
    if (!prefix.empty()) {
        bool bad = false;
        for (char ch : prefix) bad = bad || ch == '/' || py_space(ch);
        if (bad) out.emplace_back("error", "The output prefix must be one word, without /");
    }
    return out;
}

std::string PlotSpec::summary() const {
    std::vector<std::string> names;
    for (const auto& k : sets)
        if (const FigureSet* fs = figure_table().find(k)) names.push_back(fs->title);
    const std::string sep = " \xC2\xB7 ";
    return "Plots" + sep + sim + sep + snaps_text(snapshots) + sep + joined(names, "; ");
}

}  // namespace lamina::jobs
