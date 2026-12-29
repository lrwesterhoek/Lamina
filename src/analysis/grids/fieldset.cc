#include "fieldset.h"
#include "../../env_knobs.h"
#include "../../field_table.h"
#include "../base/grid.h"
#include "../base/h5util.h"
#include "../runs/manifest.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>

#include <hdf5.h>

namespace fs = std::filesystem;

namespace lamina {

namespace {

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }


const std::vector<std::string> kNoAvgVariant{"caustic", "caustic_class", "tet_touch"};
// the field table's rows of a group (src/field_table.h: one table for the binaries, lamina, Python and the app)
std::vector<const fieldtable::Row*> rows_of(fieldtable::Group g) {
    std::vector<const fieldtable::Row*> out;
    for (const auto& r : fieldtable::kRows)
        if (r.group == g) out.push_back(&r);
    return out;
}
// the four mean-field grids' files: '<velocity>' + the row's suffix after its 'vel' ('.a_vel' -> '.a_velDivMean')
const std::map<std::string, std::string> kMeanFieldFiles = [] {
    std::map<std::string, std::string> m;
    for (const auto* r : rows_of(fieldtable::kMean)) m[r->name] = std::string(r->suffix).substr(3);
    return m;
}();
// the suffixes a coarse copy takes by a rule other than the mean: bitmasks and flags ("or"), the dispersion ("mass"),
// the gas's temperature and metallicity ("gas-mass")
std::vector<std::string> coarse_rule_suffixes(const char* rule) {
    std::vector<std::string> out;
    for (const auto& r : fieldtable::kRows)
        if (fieldtable::same(r.coarse, rule)) out.push_back(r.suffix);
    return out;
}
const std::vector<std::string> kCoarseOr = coarse_rule_suffixes("or");
const std::vector<std::string> kCoarseMass = coarse_rule_suffixes("mass");
const std::vector<std::string> kCoarseGasMass = coarse_rule_suffixes("gas-mass");

bool contains(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

}  // namespace

const std::vector<FieldInfo>& fields_table() {
    static const std::vector<FieldInfo> t = [] {
        std::vector<FieldInfo> v;
        for (const auto* r : rows_of(fieldtable::kGrid)) v.push_back({r->name, r->suffix, r->ncomp, r->ps_only});
        return v;
    }();
    return t;
}

const FieldInfo* field_info(const std::string& name) {
    for (const auto& f : fields_table())
        if (f.name == name) return &f;
    return nullptr;
}

std::optional<double> velocity_scale_exp(const std::string& name) {
    // the field table's 'velocity_exp' (a mean row has its run field's); the extras made from the density (potential
    // ...) are physical, -1 there
    for (const auto& r : fieldtable::kRows)
        if (name == r.name && r.velocity_exp >= 0) return r.velocity_exp;
    return std::nullopt;
}

std::string output_estimator(const std::string& root) {
    if (auto v = read_json_file(root + ".gui.json"); v && v->is_object()) {
        const auto* e = v->as_object().if_contains("estimator");
        if (e && e->is_string() && (e->get_string() == "ps" || e->get_string() == "dtfe")) return std::string(e->get_string());
    }
    bool streams = false;
    for (const char* a : {"a_", ""})
        if (fs::is_regular_file(root + "." + a + "streams")) streams = true;
    return streams || starts_with(name_of(root), "ps") ? "ps" : "dtfe";
}

std::optional<GridExtent> grid_extent(const std::string& root) {
    const auto v = read_json_file(root + ".extent.json");
    const json::object* o = v ? v->if_object() : nullptr;
    const json::value* box = o ? o->if_contains("box_mpc") : nullptr;
    if (!box || !box->is_array()) return std::nullopt;
    GridExtent e;
    for (const auto& x : box->as_array())
        if (x.is_number()) e.box_mpc.push_back(x.to_number<double>());
    e.window = o->contains("window");
    if (const json::value* p = o->if_contains("periodic")) e.periodic = p->is_bool() && p->as_bool();
    return e;
}

// ------------------------------------------------------------------ mean-field grids
const std::vector<ExtraField>& extra_fields() {
    static const std::vector<ExtraField> t = [] {
        std::vector<ExtraField> v;
        for (const auto* r : rows_of(fieldtable::kExtra)) v.push_back({r->name, r->suffix, r->ncomp, r->from_density});
        return v;
    }();
    return t;
}

const ExtraField* extra_field(const std::string& name) {
    for (const auto& f : extra_fields())
        if (f.name == name) return &f;
    return nullptr;
}

const std::vector<std::pair<std::string, std::vector<std::string>>>& extra_options() {
    static const std::vector<std::pair<std::string, std::vector<std::string>>> t = [] {
        std::vector<std::pair<std::string, std::vector<std::string>>> v;
        for (const char* opt : fieldtable::kExtraOptions) {   // each option: the extra rows it names ('helmholtz': two)
            std::vector<std::string> names;
            for (const auto* r : rows_of(fieldtable::kExtra))
                if (fieldtable::same(r->word, opt)) names.push_back(r->name);
            v.emplace_back(opt, names);
        }
        return v;
    }();
    return t;
}

std::vector<std::string> extra_fields_of(const std::string& options) {
    std::vector<std::string> want;
    std::string word;
    auto take = [&] {
        if (word.empty()) return;
        bool found = false;
        for (const auto& [opt, fields] : extra_options())
            if (word == "all" || word == opt) {
                found = true;
                for (const auto& f : fields)
                    if (!contains(want, f)) want.push_back(f);
            }
        if (!found) {
            std::string names;
            for (const auto& [opt, _] : extra_options()) names += (names.empty() ? "" : ", ") + opt;
            fail("unknown mean-field extra '" + word + "' (one of " + names + ", or all)");
        }
        word.clear();
    };
    for (char c : options) {
        if (c == ' ' || c == ',' || c == '\t' || c == '\n') take();
        else word += c;
    }
    take();
    std::vector<std::string> out;                     // in extra_fields' order
    for (const auto& f : extra_fields())
        if (contains(want, f.name)) out.push_back(f.name);
    return out;
}

std::map<std::string, std::string> mean_field_paths(const std::string& velocity) {
    std::map<std::string, std::string> out;
    for (const auto& [nm, sfx] : kMeanFieldFiles) out[nm] = velocity + sfx;
    // the extras: the velocity's name with its 'vel' replaced ('<prefix>.a_vel' -> '<prefix>.a_phi')
    const std::string base = ends_with(velocity, "vel") ? velocity.substr(0, velocity.size() - 3) : velocity + "_";
    for (const auto& f : extra_fields()) out[f.name] = base + f.suffix;
    return out;
}

std::string mean_field_old_stamp_path(const std::string& velocity) {
    const fs::path v(velocity);
    return (v.parent_path() / (v.stem().generic_string() + ".meanfield.json")).generic_string();
}

std::string mean_field_stamp_path(const std::string& velocity) {
    const std::string root = root_of_grid(velocity);
    return manifest_section(root, "meanfield") ? manifest_path(root) : mean_field_old_stamp_path(velocity);
}

std::optional<json::object> mean_field_record(const std::string& velocity) {
    if (auto s = manifest_section(root_of_grid(velocity), "meanfield")) return s;
    const auto v = read_json_file(mean_field_old_stamp_path(velocity));
    if (!v || !v->is_object()) return std::nullopt;
    return v->as_object();
}

void clear_mean_field_stamp(const std::string& velocity) {
    std::error_code ec;
    fs::remove(mean_field_old_stamp_path(velocity), ec);
    if (fs::exists(manifest_path(root_of_grid(velocity)), ec))
        set_manifest_section(root_of_grid(velocity), "meanfield", std::nullopt);
}

void write_mean_field_stamp(const std::string& velocity, double box_mpc, const std::vector<std::string>& names,
                            const std::string& density, const std::string& gradient,
                            const std::vector<std::string>& from_gradient, const std::map<std::string, double>& factors) {
    const FileStamp st = file_stamp(velocity);
    json::object o;
    o["velocity"] = name_of(velocity);
    o["size"] = st.size;
    o["mtime_ns"] = st.mtime_ns;
    o["box_mpc"] = double(box_mpc);
    if (!density.empty()) {
        const FileStamp ds = file_stamp(density);
        json::object d;
        d["name"] = name_of(density);
        d["size"] = ds.size;
        d["mtime_ns"] = ds.mtime_ns;
        o["density"] = d;
    }
    if (!gradient.empty() && !from_gradient.empty()) {
        const FileStamp gs = file_stamp(gradient);
        json::object g;
        g["name"] = name_of(gradient);
        g["size"] = gs.size;
        g["mtime_ns"] = gs.mtime_ns;
        json::array made;
        for (const auto& nm : from_gradient) made.emplace_back(nm);
        g["fields"] = made;
        o["gradient"] = g;
    }
    json::object f, by;
    const auto paths = mean_field_paths(velocity);
    for (const auto& nm : names) {
        f[nm] = name_of(paths.at(nm));
        if (const auto it = factors.find(nm); it != factors.end()) by[nm] = it->second;
    }
    if (!by.empty()) o["factors"] = by;
    o["fields"] = f;
    set_manifest_section(root_of_grid(velocity), "meanfield", o);
    std::error_code ec;
    fs::remove(mean_field_old_stamp_path(velocity), ec);   // the manifest holds it now
}

std::vector<std::string> mean_field_from_gradient(const json::object& record) {
    std::vector<std::string> out;
    if (const auto* g = record.if_contains("gradient"); g && g->is_object())
        if (const auto* f = g->as_object().if_contains("fields"); f && f->is_array())
            for (const auto& v : f->as_array())
                if (v.is_string()) out.push_back(std::string(v.as_string()));
    return out;
}

std::map<std::string, double> mean_field_factors(const json::object& record) {
    std::map<std::string, double> out;
    if (const auto* f = record.if_contains("factors"); f && f->is_object())
        for (const auto& kv : f->as_object())
            if (kv.value().is_number()) out[std::string(kv.key())] = kv.value().to_number<double>();
    return out;
}

std::map<std::string, std::string> run_exact_extras(const std::string& velocity) {
    std::map<std::string, std::string> out;
    try {
        const auto run = manifest_section(root_of_grid(velocity), "run");
        if (!run) return out;
        const auto* files = run->if_contains("files");
        if (!files || !files->is_object()) return out;
        const std::string prefix = name_of(root_of_grid(velocity)) + ".";
        const auto paths = mean_field_paths(velocity);
        for (const char* nm : {"momentum", "density_gradient"}) {
            const auto it = paths.find(nm);
            if (it == paths.end()) continue;
            const std::string sfx = name_of(it->second).substr(prefix.size());
            const auto* rec = files->as_object().if_contains(sfx);
            if (!rec || !rec->is_object()) continue;
            const FileStamp st = file_stamp(it->second);
            if (st.ok() && json_int(rec->as_object().at("size")) == st.size &&
                json_int(rec->as_object().at("mtime_ns")) == st.mtime_ns)
                out[nm] = it->second;
        }
    } catch (const std::exception&) {
        out.clear();
    }
    return out;
}

std::map<std::string, std::string> mean_field_files(const std::string& velocity, double box_mpc) {
    std::map<std::string, std::string> out = run_exact_extras(velocity);
    try {
        const auto rec = mean_field_record(velocity);
        if (!rec) return out;
        const auto& o = *rec;
        const FileStamp st = file_stamp(velocity);
        if (!st.ok() || json_str(o.at("velocity")) != name_of(velocity) || json_int(o.at("size")) != st.size ||
            json_int(o.at("mtime_ns")) != st.mtime_ns ||
            (box_mpc > 0 && std::fabs(json_num(o.at("box_mpc")) - box_mpc) > 1e-9 * std::fabs(box_mpc)))
            return out;
        // the extras made from the density: only while the density grid is as stamped
        bool density_ok = false;
        if (const auto* d = o.if_contains("density"); d && d->is_object()) {
            const auto& dobj = d->as_object();
            const std::string dpath = (fs::path(velocity).parent_path() / json_str(dobj.at("name"))).generic_string();
            const FileStamp ds = file_stamp(dpath);
            density_ok = ds.ok() && json_int(dobj.at("size")) == ds.size && json_int(dobj.at("mtime_ns")) == ds.mtime_ns;
        }
        // the fields made from the run's own gradient grid: only while it is as stamped
        bool gradient_ok = false;
        if (const auto* g = o.if_contains("gradient"); g && g->is_object()) {
            const auto& gobj = g->as_object();
            const std::string gpath = (fs::path(velocity).parent_path() / json_str(gobj.at("name"))).generic_string();
            const FileStamp gs = file_stamp(gpath);
            gradient_ok = gs.ok() && json_int(gobj.at("size")) == gs.size && json_int(gobj.at("mtime_ns")) == gs.mtime_ns;
        }
        const std::vector<std::string> from_gradient = mean_field_from_gradient(o);
        const auto want = mean_field_paths(velocity);
        for (const auto& kv : o.at("fields").as_object()) {
            const std::string nm(kv.key());
            if (const ExtraField* x = extra_field(nm); x && x->density && !density_ok) continue;
            if (!gradient_ok && contains(from_gradient, nm)) continue;
            auto it = want.find(nm);
            if (it != want.end() && kv.value().is_string() && json_str(kv.value()) == name_of(it->second) &&
                fs::is_regular_file(it->second))
                out[nm] = it->second;
        }
    } catch (const std::exception&) {
        out = run_exact_extras(velocity);
    }
    return out;
}

// the default four (io.MEAN_FIELD_FILES), in the stamp's order
const std::vector<std::pair<std::string, int>>& mean_field_defaults() {
    static const std::vector<std::pair<std::string, int>> f = [] {
        std::vector<std::pair<std::string, int>> v;
        for (const auto* r : rows_of(fieldtable::kMean)) v.emplace_back(r->name, r->ncomp);
        return v;
    }();
    return f;
}

std::vector<std::string> MeanFieldWork::names() const {
    std::vector<std::string> out = grad_names;
    out.insert(out.end(), helm_names.begin(), helm_names.end());
    out.insert(out.end(), den_names.begin(), den_names.end());
    return out;
}

std::vector<std::string> mean_field_wanted(const std::vector<std::string>& fields) {
    std::vector<std::string> out;
    for (const auto& [name, _] : mean_field_defaults())
        if (contains(fields, name) || contains(fields, name + "_a")) out.push_back(name);
    return out;
}

std::vector<std::string> mean_field_wanted() {
    std::vector<std::string> out;
    for (const auto& [name, _] : mean_field_defaults()) out.push_back(name);
    return out;
}

MeanFieldWork mean_field_work(const std::vector<std::string>& wanted, const std::vector<std::string>& run_wrote,
                              const std::vector<std::string>& extras, const std::map<std::string, std::string>& have) {
    MeanFieldWork w;
    auto ncomp = [](const std::string& nm) {
        for (const auto& [f, k] : mean_field_defaults())
            if (f == nm) return k;
        return extra_field(nm)->ncomp;
    };
    auto want = [&](const std::string& nm, std::vector<std::string>& into) {
        if (have.count(nm)) return;
        into.push_back(nm);
        w.comps += ncomp(nm);
    };
    for (const auto& nm : wanted)
        if (!contains(run_wrote, nm)) want(nm, w.grad_names);
    for (const auto& x : extras) {
        if (!extra_field(x)) throw std::runtime_error("unknown mean-field extra " + x);
        want(x, x == "qcriterion" || x == "helicity"                       ? w.grad_names
                : x == "velocity_curl_free" || x == "velocity_rotational" ? w.helm_names
                                                                          : w.den_names);
    }
    // the stage: one output's components (the tidal tensor's six at most); the gradient pass stages nothing
    for (const auto& nm : w.helm_names) w.staged_cubes = std::max(w.staged_cubes, ncomp(nm));
    for (const auto& nm : w.den_names)
        if (nm != "momentum") w.staged_cubes = std::max(w.staged_cubes, ncomp(nm));
    return w;
}

// ------------------------------------------------------------------ coarse copies
std::vector<std::string> coarse_grid_suffixes() {
    std::set<std::string> base;                       // the field table's rows with a coarse rule
    for (const auto& r : fieldtable::kRows)
        if (r.coarse[0] != '\0') base.insert(r.suffix);
    std::set<std::string> out;
    for (const auto& s : base)
        for (const char* p : {"a_", ""}) out.insert(std::string(p) + s);
    return {out.begin(), out.end()};
}

std::string coarse_mode(const std::string& suffix) {
    const std::string s = starts_with(suffix, "a_") ? suffix.substr(2) : suffix;
    return contains(kCoarseOr, s) ? "or" : contains(kCoarseMass, s) ? "mass" : contains(kCoarseGasMass, s) ? "gas-mass" : "mean";
}

std::string copy_mode(const std::string& root, const std::string& sfx) {
    const std::string m = coarse_mode(sfx);
    const std::string pass = starts_with(sfx, "a_") ? "a_" : "";
    if (sfx == pass + "vel")                // the velocity: the block's momentum over its mass, with the density beside
        return fs::is_regular_file(root + "." + pass + "den") ? "mass-vel" : "mean";
    if (m == "gas-mass") return fs::is_regular_file(root + "." + pass + "gasDen") ? m : "mean";
    if (m != "mass") return m;
    if (!fs::is_regular_file(root + "." + pass + "den")) return "mean";
    return fs::is_regular_file(root + "." + pass + "vel") ? "mass" : "mass-den";
}

namespace {
// the rule a stamp says a copy took (one written before the rules were recorded: the rules of then)
std::string stamped_mode(const std::string& sfx, const json::object& rec) {
    if (rec.contains("mode")) return json_str(rec.at("mode"));
    const std::string s = starts_with(sfx, "a_") ? sfx.substr(2) : sfx;
    return contains(kCoarseOr, s) ? "or" : "mean";
}
// the other full grids a copy was weighted by (the density, the velocity) as the stamp names them
bool deps_unchanged(const std::string& root, const json::object& rec) {
    const json::value* d = rec.if_contains("deps");
    if (!d || !d->is_object()) return true;
    for (const auto& kv : d->as_object()) {
        const FileStamp st = file_stamp(root + "." + std::string(kv.key()));
        const auto& r = kv.value().as_object();
        if (!st.ok() || st.size != json_int(r.at("size")) || st.mtime_ns != json_int(r.at("mtime_ns"))) return false;
    }
    return true;
}
}  // namespace

std::string coarse_dir(const std::string& root, int level) {
    return (fs::path(root).parent_path() / ("coarse" + std::to_string(level))).generic_string();
}
bool is_coarse_file(const std::string& path) { return fs::path(path).parent_path().filename().generic_string().rfind("coarse", 0) == 0; }

std::string coarse_own_stamp_path(const std::string& root, int level) {
    return (fs::path(coarse_dir(root, level)) / (name_of(root) + ".coarse.json")).generic_string();
}

namespace {
std::optional<json::object> manifest_coarse_level(const std::string& root, int level) {
    const auto c = manifest_section(root, "coarse");
    const json::value* l = c ? c->if_contains(std::to_string(level)) : nullptr;
    if (!l || !l->is_object()) return std::nullopt;
    return l->as_object();
}
}  // namespace

std::string coarse_stamp_path(const std::string& root, int level) {
    const std::string stamp = coarse_own_stamp_path(root, level);
    return !fs::is_regular_file(stamp) && manifest_coarse_level(root, level) ? manifest_path(root) : stamp;
}

// A stamp file beside a manifest that has the level too is the later one: a run's, of the grids it made copies of
std::optional<json::object> coarse_record(const std::string& root, int level) {
    auto l = manifest_coarse_level(root, level);
    const auto v = read_json_file(coarse_own_stamp_path(root, level));
    if (!v || !v->is_object()) return l;
    return l ? newer_copies_record(*l, v->as_object()) : v->as_object();
}

json::object newer_copies_record(const json::object& older, const json::object& newer) {
    const json::value *was = older.if_contains("files"), *now = newer.if_contains("files");
    for (const char* key : {"format", "prefix", "level", "n", "itemsize", "brick"}) {
        const json::value *a = older.if_contains(key), *b = newer.if_contains(key);
        if (!a != !b || (a && !(*a == *b))) return newer;                  // (of other grids)
    }
    if (!was || !was->is_object() || !now || !now->is_object()) return newer;
    json::object files = was->as_object(), out = newer;
    for (const auto& kv : now->as_object()) {
        files.erase(kv.key());
        files[kv.key()] = kv.value();
    }
    out["files"] = files;
    return out;
}

void write_coarse_record(const std::string& root, int level, const json::object& record) {
    update_manifest(root, [&](json::object& m) {
        json::object c = m.contains("coarse") && m.at("coarse").is_object() ? m.at("coarse").as_object() : json::object{};
        c[std::to_string(level)] = record;
        json::object sorted;                              // the levels from the finest down
        std::vector<int> levels;
        for (const auto& kv : c) levels.push_back(std::atoi(std::string(kv.key()).c_str()));
        std::sort(levels.rbegin(), levels.rend());
        for (int lv : levels) sorted[std::to_string(lv)] = c.at(std::to_string(lv));
        m["coarse"] = sorted;
    });
    std::error_code ec;
    fs::remove(coarse_own_stamp_path(root, level), ec);   // the manifest holds it now
}

void clear_coarse_record(const std::string& root, int level) {
    std::error_code ec;
    fs::remove(coarse_own_stamp_path(root, level), ec);
    if (!manifest_coarse_level(root, level)) return;
    update_manifest(root, [&](json::object& m) {
        if (!m.contains("coarse") || !m.at("coarse").is_object()) return;
        json::object c = m.at("coarse").as_object();
        c.erase(std::to_string(level));
        if (c.empty()) m.erase("coarse");
        else m["coarse"] = c;
    });
}

std::map<std::string, std::string> coarse_files(const std::string& root, int level) {
    std::map<std::string, std::string> out;
    try {
        const auto rec = coarse_record(root, level);
        if (!rec) return out;
        const auto& o = *rec;
        if (int(json_num(o.at("level"))) != level || json_str(o.at("prefix")) != name_of(root)) return out;
        const int64_t n = json_int(o.at("n")), item = json_int(o.at("itemsize"));
        for (const auto& kv : o.at("files").as_object()) {
            const std::string sfx(kv.key());
            const std::string full = root + "." + sfx;
            const std::string copy = (fs::path(coarse_dir(root, level)) / (name_of(root) + "." + sfx)).generic_string();
            const FileStamp st = file_stamp(full), cst = file_stamp(copy);
            if (!st.ok() || !cst.ok()) continue;
            const int64_t ncomp = st.size / (n * n * n * item);
            const auto& rec = kv.value().as_object();
            if (st.size == json_int(rec.at("size")) && st.mtime_ns == json_int(rec.at("mtime_ns")) &&
                ncomp >= 1 && cst.size == int64_t(level) * level * level * ncomp * item &&
                stamped_mode(sfx, rec) == copy_mode(root, sfx) && deps_unchanged(root, rec))
                out[sfx] = copy;
        }
    } catch (const std::exception&) {
        out.clear();
    }
    return out;
}

bool run_face_gradient(const std::string& runlog) {
    const std::string text = read_text(runlog);
    if (text.empty()) return false;
    if (text.find("'--face-gradient' is off for this pass") != std::string::npos) return false;
    // the header's last 'velocity gradient :' line: from EXACT FACE sums?
    static const std::regex line(R"((^|\n)\s*velocity gradient\s+:\s+(from EXACT FACE)?)");
    bool found = false, face = false;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), line); it != std::sregex_iterator(); ++it) {
        found = true;
        face = (*it)[2].matched;
    }
    return found && face;
}


std::pair<int64_t, int> grid_shape_of(const std::string& path, int ncomp) {
    const FileStamp st = file_stamp(path);
    if (!st.ok()) return {0, 0};
    for (int item : {4, 8}) {
        const int64_t n = int64_t(std::llround(std::cbrt(double(st.size) / item / ncomp)));
        if (n > 0 && n * n * n * ncomp * item == st.size) return {n, item};
    }
    return {0, 0};
}

std::string first_combined_in(const std::string& dir) {
    std::vector<std::string> found;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string nm = e.path().filename().generic_string();
        if (starts_with(nm, "combined_") && ends_with(nm, ".hdf5")) found.push_back(e.path().generic_string());
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? "" : found.front();
}

std::string sized_grid_prefix(const std::string& dir, const std::string& base) {
    std::string best;
    uintmax_t best_size = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string nm = e.path().filename().generic_string();
        for (const char* suf : {".a_den", ".den"}) {
            if (!starts_with(nm, base) || !ends_with(nm, suf)) continue;
            const std::string pre = nm.substr(0, nm.size() - std::string(suf).size());
            if (pre.size() <= base.size() || pre.find('.') != std::string::npos) continue;   // the plain set, or other
            std::error_code se;
            const uintmax_t size = fs::file_size(e.path(), se);
            if (se) continue;
            if (best.empty() || size > best_size || (size == best_size && pre < best)) {
                best = pre;
                best_size = size;
            }
        }
    }
    return best;
}

std::string require_data_root() {
    const char* env = ::Env::value("LAMINA_DATA_ROOT");
    if (env && *env) return py_path(expand_user(env));
    fail("no data folder: set LAMINA_DATA_ROOT to the folder that holds the simulations");
}

std::string sim_dir(const std::string& sim) {
    const std::string root = require_data_root();
    const std::string flat = py_path(root + "/" + sim);
    const std::string family = py_path(root + "/" + sim.substr(0, sim.find('-')));
    if (fs::is_directory(flat)) return flat;
    if (family != flat && fs::is_directory(family)) return py_path(family + "/" + sim);
    return flat;
}

std::string snapdir_path(const std::string& sim, int snap) {
    char b[32];
    std::snprintf(b, sizeof b, "snapdir_%03d", snap);
    return py_path(sim_dir(sim) + "/" + b);
}

std::string require_sim(const std::string& sim) {
    if (!sim.empty()) return sim;
    const char* env = ::Env::value("LAMINA_SIM");
    if (env && *env) return env;
    // the simulations under the data root (dtfelib.cli.find_sims): folders, flat or one level down, that hold a snapdir
    std::string listed;
    try {
        const std::string root = require_data_root();
        std::vector<std::string> names;
        std::error_code ec;
        auto has_snapdir = [](const fs::path& d) {
            std::error_code e2;
            for (const auto& c : fs::directory_iterator(d, e2))
                if (starts_with(c.path().filename().generic_string(), "snapdir_")) return true;
            return false;
        };
        std::vector<fs::path> cands;
        for (const auto& e : fs::directory_iterator(root, ec)) {
            cands.push_back(e.path());
            std::error_code e3;
            if (e.is_directory(e3))
                for (const auto& c : fs::directory_iterator(e.path(), e3)) cands.push_back(c.path());
        }
        for (const auto& d : cands) {
            std::error_code e4;
            if (fs::is_directory(d, e4) && has_snapdir(d)) names.push_back(d.filename().generic_string());
        }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (size_t i = 0; i < names.size(); i++) listed += (i ? ", " : "") + names[i];
        if (!listed.empty()) listed = " (under " + root + ": " + listed + ")";
    } catch (const std::exception&) {
    }
    fail("no simulation given: pass --sim NAME or set LAMINA_SIM=NAME" + listed);
}

SnapshotMeta read_snapshot_meta(const std::string& combined) {
    const h5::Gate gate;
    {
        H5Quiet q;
        if (H5Fis_hdf5(combined.c_str()) <= 0)       // say why (h5py's words), not only that the header is missing
            fail(combined + ": unable to open the snapshot header (file signature not found: not an HDF5 file)");
    }
    auto need = [&](const char* nm) {
        auto v = h5_attr(combined, "Header", nm);
        if (!v || v->empty()) fail(combined + ": no Header/" + nm);
        return *v;
    };
    SnapshotMeta m;
    m.box_mpc = need("BoxSize")[0] / 1000.0;
    const auto np = need("NumPart_ThisFile");
    m.n_particles = np.size() > 1 ? int64_t(np[1]) : 0;
    double mass = need("MassTable")[1];
    if (mass <= 0) {
        // per-particle masses: the first one (rare for the -Dark runs)
        H5Quiet q;
        const hid_t f = H5Fopen(combined.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (f >= 0) {
            const hid_t d = H5Dopen2(f, "PartType1/Masses", H5P_DEFAULT);
            if (d >= 0) {
                const hid_t sp = H5Dget_space(d);
                hsize_t one = 1, zero = 0;
                H5Sselect_hyperslab(sp, H5S_SELECT_SET, &zero, nullptr, &one, nullptr);
                const hid_t ms = H5Screate_simple(1, &one, nullptr);
                H5Dread(d, H5T_NATIVE_DOUBLE, ms, sp, H5P_DEFAULT, &mass);
                H5Sclose(ms);
                H5Sclose(sp);
                H5Dclose(d);
            }
            H5Fclose(f);
        }
    }
    const auto h = h5::snapshot_value(h5::open_file(combined), "HubbleParam");
    if (!h) fail(combined + ": no Header/HubbleParam");
    m.hubble_h = *h;
    if (!h5_attr_exists(combined, "Header", "HFreeUnits")) mass /= m.hubble_h;
    m.particle_mass = mass;
    m.redshift = need("Redshift")[0];
    m.rho_bar = double(m.n_particles) * mass / std::pow(m.box_mpc, 3.0);   // Python's box ** 3 is pow()
    return m;
}

// the same for the grids of a file of one's own, by the settings beside them ('<root>.gui.json'): the box and redshift said
// there, the rest from the file's header when it has one. nullopt without them, and for a part of a box or an uneven one
std::optional<SnapshotMeta> own_file_meta(const std::string& root) {
    const auto v = read_json_file(root + ".gui.json");
    if (!v || !v->is_object()) return std::nullopt;
    const json::object& o = v->as_object();
    const json::value *file = o.if_contains("input_file"), *box = o.if_contains("box_mpc"), *window = o.if_contains("window");
    if (!file || !file->is_string() || !box || !box->is_array() || box->as_array().size() != 6) return std::nullopt;
    if (window && window->is_array() && !window->as_array().empty()) return std::nullopt;
    std::vector<double> b;
    for (const auto& x : box->as_array()) b.push_back(x.is_number() ? x.to_number<double>() : 0.0);
    const double side = b[1] - b[0];
    if (!(side > 0) || std::abs(b[3] - b[2] - side) > 1e-6 * side || std::abs(b[5] - b[4] - side) > 1e-6 * side) return std::nullopt;
    SnapshotMeta m;
    try {
        m = read_snapshot_meta(std::string(file->as_string()));
    } catch (const std::exception&) {                    // (no HDF5 file, or a header without them)
    }
    m.box_mpc = side;
    if (const json::value* z = o.if_contains("redshift"); z && z->is_number()) m.redshift = z->to_number<double>();
    m.rho_bar = double(m.n_particles) * m.particle_mass / std::pow(side, 3.0);
    return m;
}

// ------------------------------------------------------------------ FieldSet
FieldSet::FieldSet(const std::string& dir, const std::string& meth, bool avg, const std::string& pfx)
    : snapdir(dir), averaged(avg) {
    if (!fs::is_directory(snapdir)) fail("snapshot directory not found: " + snapdir);
    if (!pfx.empty()) {
        std::string p = pfx;
        while (!p.empty() && p.back() == '.') p.pop_back();
        prefix = p + ".";
        method = meth == "auto" ? "ps" : meth;
    } else {
        if (meth == "auto") {
            const bool ps = has_fields("ps_output."), dt = has_fields("output.");
            if (ps && dt) {
                std::cout << name_of(snapdir) << ": PS-DTFE and standard DTFE grids found, PS-DTFE taken" << std::endl;
                method = "ps";
            } else if (ps) method = "ps";
            else if (dt) method = "dtfe";
            else if (!sized_grid_prefix(snapdir, "ps_output").empty()) method = "ps";
            else if (!sized_grid_prefix(snapdir, "output").empty()) method = "dtfe";
            else fail("no DTFE output fields (ps_output.*/output.*, or a sized set such as ps_output1024.*) in " + snapdir);
        } else {
            method = meth;
        }
    }
    if (method != "ps" && method != "dtfe") fail("method must be 'ps', 'dtfe' or 'auto', got '" + meth + "'");
    if (pfx.empty()) {
        const std::string base = method == "ps" ? "ps_output" : "output";
        prefix = base + ".";
        if (!has_fields(prefix))                  // a sized set (ps_output1024.*, as written with OUTPUT_PREFIX)
            if (const std::string sized = sized_grid_prefix(snapdir, base); !sized.empty()) prefix = sized + ".";
    } else if (!has_fields(prefix))
        fail("no field grids with prefix '" + prefix + "' in " + snapdir + " (written with run_ps_dtfe.sh OUTPUT_PREFIX=" +
             prefix.substr(0, prefix.size() - 1) + "?)");
    const std::string combined = first_combined_in(snapdir);
    if (!combined.empty()) meta = read_snapshot_meta(combined);
    else if (const auto own = own_file_meta(root())) meta = *own;
    else fail("no combined_*.hdf5 snapshot in " + snapdir + " (needed for units)");
    if (const auto part = grid_extent(root())) {
        bool whole = !part->window;
        for (size_t i = 0; i + 1 < part->box_mpc.size(); i += 2)
            whole = whole && std::abs(part->box_mpc[i + 1] - part->box_mpc[i] - meta.box_mpc) <= 1e-4 * meta.box_mpc;
        if (!whole)
            fail(root() + ": grids of a part of the box (" + (part->window ? "--grid-window" : "--region or --box") +
                 "): this needs the whole box's");
    }
}

bool FieldSet::has_fields(const std::string& pfx) const {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(snapdir, ec)) {
        const std::string nm = e.path().filename().generic_string();
        if (!starts_with(nm, pfx)) continue;
        std::string rest = nm.substr(pfx.size());
        if (starts_with(rest, "a_")) rest = rest.substr(2);
        for (const auto& f : fields_table())
            if (f.suffix == rest) return true;
    }
    return false;
}

std::string FieldSet::field_path(const std::string& name) const {
    const FieldInfo* f = field_info(name);
    if (!f) fail("unknown field '" + name + "'");
    if (f->ps_only && method != "ps") fail("field '" + name + "' is only produced by PS-DTFE (method='ps')");
    const std::string avg = averaged && !contains(kNoAvgVariant, name) ? "a_" : "";
    return (fs::path(snapdir) / (prefix + avg + f->suffix)).generic_string();
}

bool FieldSet::has(const std::string& name) const {
    try {
        return fs::is_regular_file(field_path(name));
    } catch (const std::exception&) {
        return false;
    }
}

std::string FieldSet::root() const { return (fs::path(snapdir) / prefix.substr(0, prefix.size() - 1)).generic_string(); }

bool FieldSet::face_gradient() const {
    if (method != "ps") return false;
    if (fs::exists(field_path("divergence_streams"))) return true;
    if (averaged && fs::exists(field_path("mass_flux_divergence"))) return true;   // (written only by the face gradient)
    return run_face_gradient((fs::path(snapdir) / (prefix + "runlog")).generic_string());
}

int64_t FieldSet::grid_n() const {
    if (n_) return n_;
    for (const char* probe : {"density", "velocity"}) {
        const std::string p = field_path(probe);
        if (fs::exists(p)) {
            auto [n, item] = grid_shape_of(p, field_info(probe)->ncomp);
            if (!n) fail(p + ": not an N^3 x " + std::to_string(field_info(probe)->ncomp) + " float32 or float64 grid");
            n_ = n;
            return n_;
        }
    }
    fail("no density/velocity file to infer grid size in " + snapdir);
}

int FieldSet::dtype_bytes(const std::string& name) const {
    const std::string p = field_path(name);
    const int64_t n = grid_n(), nc = field_info(name)->ncomp;
    const FileStamp st = file_stamp(p);
    if (!st.ok()) fail("no " + name + " grid (" + p + ")");
    for (int item : {4, 8})
        if (st.size == n * n * n * nc * item) return item;
    fail(p + ": " + std::to_string(st.size) + " bytes is neither " + std::to_string(n) + "^3 x " + std::to_string(nc) +
         " float32 nor float64");
}

float FieldSet::scale_factor32(const std::string& name) const {
    const auto e = velocity_scale_exp(name);
    if (!e) return 1.0f;
    return float(std::pow(1.0 / (1.0 + meta.redshift), *e));
}

template <class T>
std::vector<T> FieldSet::load_as(const std::string& name, bool scaled, int64_t row) const {
    const std::string p = field_path(name);
    if (!fs::exists(p)) fail(p + " (field '" + name + "', method '" + method + "')");
    const int item = dtype_bytes(name);
    if (sizeof(T) < size_t(item)) fail(p + ": a float64 grid, not read as float32");
    const int64_t n = grid_n(), count = n * n * n * field_info(name)->ncomp;
    if (!std::ifstream(p, std::ios::binary)) fail("cannot open " + p);
    // read in runs of 'len' values, kept 'step' apart: the rows, or a whole chunk
    const bool rows = row > n;
    const int64_t chunk = rows ? std::max<int64_t>(1, (int64_t(1) << 21) / n) * n : int64_t(1) << 21;     // values a thread takes at a time
    const int64_t len = rows ? n : chunk, step = rows ? row : chunk;
    std::vector<T> out;
    large_zeros(out, rows ? count / n * row : count);
    const float fac = scaled ? scale_factor32(name) : 1.0f;
    const bool own_type = sizeof(T) == size_t(item);
    std::atomic<bool> cut{false};
#pragma omp parallel
    {
        std::ifstream f(p, std::ios::binary);
        std::vector<float> buf;
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < (count + chunk - 1) / chunk; c++) {
            if (!cut) f.seekg(std::streamoff(c * chunk) * item);
            for (int64_t at = c * chunk; at < std::min((c + 1) * chunk, count) && !cut; at += len) {
                const int64_t m = std::min(len, count - at);
                T* const to = out.data() + at / len * step;
                if (!own_type) buf.resize(size_t(m));
                if (!f.read(own_type ? reinterpret_cast<char*>(to) : reinterpret_cast<char*>(buf.data()), std::streamsize(m) * item)) {
                    cut = true;
                    break;
                }
                // the factor in the file's type (float32: v * fac in float32), then widened where the result is double
                if (!own_type)
                    for (int64_t i = 0; i < m; i++) to[i] = T(fac != 1.0f ? buf[size_t(i)] * fac : buf[size_t(i)]);
                else if (fac != 1.0f)
                    for (int64_t i = 0; i < m; i++) to[i] = to[i] * T(fac);
            }
        }
    }
    if (cut) fail(p + ": shorter than " + std::to_string(count) + " values");
    return out;
}
template std::vector<float> FieldSet::load_as<float>(const std::string&, bool, int64_t) const;
template std::vector<double> FieldSet::load_as<double>(const std::string&, bool, int64_t) const;

std::vector<double> FieldSet::load(const std::string& name, bool scaled) const { return load_as<double>(name, scaled); }

template <class T>
std::vector<T> FieldSet::density_mean_as(int64_t row) const {
    std::vector<T> raw = load_as<T>("density", true, row);
    // the convention from every 997th value (FieldSet._density_convention)
    const int64_t n = grid_n(), step = std::max(n, row);
    double s = 0;
    int64_t c = 0;
    for (int64_t i = 0; i < n * n * n; i += 997, c++) s += double(raw[size_t(i / n * step + i % n)]);
    const double m = c ? s / double(c) : 1.0;
    std::string conv;
    if (m > 0.2 && m < 5.0) {
        conv = "mean";
    } else if (m / meta.rho_bar > 0.2 && m / meta.rho_bar < 5.0) {
        conv = "physical";
    } else {
        const double ratio = m / meta.rho_bar;
        conv = std::fabs(std::log10(std::max(m, 1e-30))) < std::fabs(std::log10(std::max(ratio, 1e-30))) ? "mean" : "physical";
        std::cout << "[dtfelib] WARNING: " << name_of(snapdir) << ": density grid mean " << fmt_g(m, 4)
                  << " matches neither rho/rho_bar (~1) nor the physical mean; proceeding as units='" << conv << "'."
                  << std::endl;
    }
    if (conv == "physical") {
        if (dtype_bytes("density") == 4) {
            const float rb = float(meta.rho_bar);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(raw.size()); i++) raw[size_t(i)] = T(float(raw[size_t(i)]) / rb);
        } else {
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(raw.size()); i++) raw[size_t(i)] = T(double(raw[size_t(i)]) / meta.rho_bar);
        }
    }
    return raw;
}
template std::vector<float> FieldSet::density_mean_as<float>(int64_t) const;
template std::vector<double> FieldSet::density_mean_as<double>(int64_t) const;

std::vector<double> FieldSet::density_mean() const { return density_mean_as<double>(); }

std::string FieldSet::describe() const {
    char b[512];
    const std::string def = method == "ps" ? "ps_output." : "output.";
    const std::string pfx = prefix == def ? "" : ", prefix='" + prefix + "'";
    std::snprintf(b, sizeof b, "FieldSet(%s, method='%s'%s, grid=%lld^3, box=%.2f Mpc, z=%.2f, rho_bar=%.3fe10 Msun/Mpc^3)",
                  name_of(snapdir).c_str(), method.c_str(), pfx.c_str(), (long long)grid_n(), meta.box_mpc, meta.redshift,
                  meta.rho_bar);
    return b;
}

std::pair<std::string, std::string> run_velocity_weighting(const std::string& method, const std::string& runlog) {
    if (method != "ps") return {"volume", "standard DTFE: the volume average"};
    const std::string name = fs::path(runlog).filename().generic_string();
    std::ifstream f(runlog, std::ios::binary);
    if (!f) return {"volume", "no " + name + ": the volume weighting (PS-DTFE's) assumed"};
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    static const std::regex moments(R"(^\s*velocity moments\s+:\s+volume-weighted)");
    static const std::regex flag(R"((^|\s)--ps-volume-weighted(\s|$))");
    bool has_moments = false, has_flag = false;
    std::istringstream lines(text);
    for (std::string ln; std::getline(lines, ln);) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        has_moments = has_moments || std::regex_search(ln, moments);
        has_flag = has_flag || std::regex_search(ln, flag);
    }
    if (has_moments) return {"volume", name + ": its header line 'velocity moments : volume-weighted'"};
    if (has_flag) return {"volume", name + ": --ps-volume-weighted"};
    return {"mass", name + ": no --ps-volume-weighted and no 'velocity moments' header line (an older PS-DTFE run, "
                           "mass-weighted)"};
}

}  // namespace lamina
