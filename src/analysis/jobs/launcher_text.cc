// The run tabs' shared words and the presets (launcher_text.h).
#include "launcher_text.h"

#include <algorithm>
#include <map>
#include "../../posix_compat.h"

#include "../../field_table.h"
#include "jobs_detail.h"
#include "preset_tables.h"

namespace lamina::texts {

// ---------------------------------------------------------------- labels
std::string ui(const std::string& key) {
    static const std::map<std::string, std::string> labels = {
        {"preset", "Start from a preset"},
        {"estimator_quality", "Estimator and quality"},
        {"quality", "Quality"},
        {"fields", "Fields"},
        {"ps_options", "PS-DTFE"},
        {"slice", "Hi-res slice"},
        {"more", "More"},
        {"select_all", "All"},
        {"select_none", "None"},
        {"select_not_run", "Not yet run"},
        {"select_with_grids", "With grids"},
        {"select_not_merged", "Not merged"},
        {"save_preset", "Save as preset…"},
        {"delete_preset", "Delete"},
        {"choose_preset", "Choose a preset"},
        {"setup", "Settings…"},
    };
    auto it = labels.find(key);
    return it == labels.end() ? "" : it->second;
}

std::string field_label(const std::string& name, const std::string& fallback) {
    const std::string base = name.size() >= 2 && name.compare(name.size() - 2, 2, "_a") == 0
                                 ? name.substr(0, name.size() - 2)
                                 : name;
    for (const auto& r : fieldtable::kRows)         // the field table's label (src/field_table.h)
        if (r.group != fieldtable::kMean && base == r.name) return r.label;
    return fallback;
}

std::string extra_label(const std::string& option) {
    if (option == "helmholtz") return "Helmholtz split";     // (two fields of the table)
    for (const auto& r : fieldtable::kRows)
        if (r.group == fieldtable::kExtra && option == r.word) return r.label;
    return option;
}

std::string tng_label(const std::string& field) {
    const std::string label = field_label(field, field), whose = "TNG's ";
    return label.rfind(whose, 0) == 0 ? label.substr(whose.size()) : label;
}

const std::vector<std::pair<std::string, std::string>>& ps_fields() {
    static const std::vector<std::pair<std::string, std::string>> f = {
        {"density_a", "density"},       {"velocity_a", "velocity"}, {"gradient_a", "velocity gradient"},
        {"divergence_a", "divergence"}, {"shear_a", "shear"},       {"vorticity_a", "vorticity"},
        {"dispersion_a", "velocity dispersion"},
    };
    return f;
}

std::string quality_tip(const std::string& q) {
    static const std::map<std::string, std::string> tips = {{"smooth", "Rounder shapes from few particles; slower"},
                                                            {"fast", "Noisier cell averages"}};
    auto it = tips.find(q);
    return it == tips.end() ? "" : it->second;
}

const std::vector<Choice>& outputs() {
    static const std::vector<Choice> o = {
        {"grids", "Grid files", ""},
        {"stack", "Slice stack", "Written slice by slice: large grids fit in memory"},
    };
    return o;
}

const std::vector<Choice>& stack_methods() {
    static const std::vector<Choice> m = {
        {"exact", "Exact cell averages", ""},
        {"point", "Point values", ""},
    };
    return m;
}

const std::vector<Choice>& run_modes() {
    static const std::vector<Choice> m = {
        {"gentle", "Gentle", "Half the performance cores: the computer stays usable"},
        {"balanced", "Balanced", "Most of the performance cores"},
        {"performance", "Performance", "Every core"},
    };
    return m;
}

const std::vector<std::pair<int64_t, std::string>>& input_types() {
    static const std::vector<std::pair<int64_t, std::string>> t = {
        {105, "Gadget HDF5 (.hdf5)"},
        {101, "Gadget binary (type 1/2)"},
        {111, "Text: x y z mass per line"},
        {112, "Text: x y z per line"},
    };
    return t;
}

// ---------------------------------------------------------------- presets
// every setting of a run but its snapshots, its names, its file's description and how much of the memory it may take
const std::vector<std::string>& preset_keys() {
    static const std::vector<std::string> keys = {
        "estimator", "output", "quality", "grid", "run_mode", "fields", "caustics", "caustic_cusps", "slice_plane", "slice_vel_grad",
        // a new hi-res slice (jobs::PipelineSpec, as JobTabs::preset_dict names them)
        "slice_nu", "slice_adaptive", "slice_axis", "slice_center", "slice_planes", "slice_thickness", "slice_supersample", "slice_window", "slice_render",
        "stack_fields", "stack_columns", "stack_method",
        "keep_tess", "brick_grids", "mean_field_extra", "tng_fields", "tables", "stream_twins", "density_weighted", "precision", "nsub", "smooth_sites",
        // a file of one's own
        "window", "halo_release", "elements", "subdivide", "lattice_sites", "cell_streams", "flat_tets", "pts_vel_grad", "per_stream",
        "per_stream_ids", "extra_args"};
    return keys;
}

namespace {
// what a preset sets, in a line (one of an older version names less)
std::string preset_text(const json::object& p) {
    const auto text = [&](const char* k) {
        const json::value* v = p.if_contains(k);
        return v && v->is_string() ? std::string(v->as_string()) : std::string();
    };
    const auto number = [&](const char* k) {
        const json::value* v = p.if_contains(k);
        return v && v->is_number() ? v->to_number<double>() : 0.0;
    };
    const auto on = [&](const char* k) {
        const json::value* v = p.if_contains(k);
        return v && v->is_bool() && v->as_bool();
    };
    const auto has = [&](const char* k, const std::string& f) {
        const json::value* v = p.if_contains(k);
        if (v && v->is_array())
            for (const auto& x : v->as_array())
                if (x.is_string() && x.as_string() == f) return true;
        return false;
    };
    std::vector<std::string> head, parts;
    if (number("grid") > 0) head.push_back(std::to_string(int64_t(number("grid"))) + "³");
    const bool dtfe = text("estimator") == "dtfe", stack = !dtfe && text("output") == "stack";
    if (dtfe) head.push_back("standard DTFE");
    if (stack) {
        head.push_back("slice stack,");
        for (const auto& m : stack_methods())
            if (m.key == text("stack_method")) head.push_back(m.text);
        for (const auto& f : jobs::kStackFields)
            if (has("stack_fields", f.name)) parts.push_back(f.label);
        if (on("stack_columns")) parts.push_back("column copy");
    } else {
        if (jobs::detail::one_of(jobs::kQualities, text("quality"))) head.push_back(jobs::quality_name(text("quality")));
        for (const auto& [name, label] : ps_fields())
            if (has("fields", name)) parts.push_back(field_label(name, label));
        if (on("caustics") && !dtfe) parts.push_back(on("caustic_cusps") ? "caustics with cusps" : "caustics");
        if (const std::string plane = text("slice_plane"); plane == "largest") parts.push_back("the largest hi-res slice");
        else if (plane == "new") parts.push_back("a new hi-res slice" + (number("slice_nu") > 0 ? " of " + std::to_string(int64_t(number("slice_nu"))) + "²" : std::string()));
        else if (!plane.empty()) parts.push_back("a hi-res slice");
        const size_t extra = jobs::words(text("mean_field_extra") + " " + text("tng_fields") + (dtfe ? "" : " " + text("stream_twins") + " " + text("density_weighted"))).size();
        if (extra) parts.push_back(std::to_string(extra) + " extra grid" + (extra > 1 ? "s" : ""));
        if (text("precision") == "double") parts.push_back("double precision");
        if (on("keep_tess")) parts.push_back("a tessellation for zooms");
        if (const size_t n = jobs::words(explore::needs::without(text("tables"), "")).size(); n) parts.push_back(std::to_string(n) + (n > 1 ? " tables" : " table") + " for Explore");
    }
    std::string out;
    for (const auto& h : head) out += (out.empty() ? "" : " ") + h;
    for (size_t i = 0; i < parts.size(); i++) out += (i ? ", " : out.empty() ? "" : ": ") + parts[i];
    return out;
}
}  // namespace

const std::vector<std::pair<std::string, Preset>>& builtin_presets() {
    static const std::vector<std::pair<std::string, Preset>> p = [] {
        std::vector<std::pair<std::string, Preset>> v;
        const jobs::RunSpec start;                   // the settings that the pages start with
        json::array fields;
        for (const auto& f : start.fields) fields.emplace_back(f);
        const json::object standard{{"grid", start.grid},
                                    {"quality", start.quality},
                                    {"fields", fields},
                                    {"caustics", start.caustics},
                                    {"caustic_cusps", start.caustic_cusps},
                                    {"slice_plane", ""}};
        json::object quick = standard, publication = standard;
        quick["grid"] = 128, quick["quality"] = "fast", quick["fields"] = json::array{"density_a", "velocity_a"};
        quick["caustics"] = false;
        publication["slice_plane"] = "largest", publication["slice_vel_grad"] = true;
        // (what the presets of Explore and the 3D view read, for all of them)
        json::object folds = standard;
        folds["estimator"] = "ps", folds["output"] = "grids", folds["caustics"] = true, folds["keep_tess"] = true;
        folds["tables"] = explore::needs::without("all", "");
        for (const auto& [name, set] : {std::pair{"Quick look", quick}, {"Standard", standard}, {"Publication", publication}, {"Voids and folds", folds}})
            v.push_back({name, {preset_text(set), set}});
        return v;
    }();
    return p;
}

bool preset_fits(const std::string& name, bool own_file) {
    const auto p = own_file && is_builtin(name) ? preset(name, {}) : std::nullopt;
    return !p || p->settings.at("slice_plane").as_string().empty();
}

bool is_builtin(const std::string& name) {
    for (const auto& [n, _] : builtin_presets())
        if (n == name) return true;
    return false;
}

std::vector<std::string> preset_names(const json::object& user) {
    std::vector<std::string> out;
    for (const auto& [n, _] : builtin_presets()) out.push_back(n);
    for (const auto& kv : user)
        if (!is_builtin(std::string(kv.key()))) out.emplace_back(kv.key());
    return out;
}

std::optional<Preset> preset(const std::string& name, const json::object& user) {
    for (const auto& [n, p] : builtin_presets())
        if (n == name) return p;
    if (const json::value* v = user.if_contains(name); v && v->is_object()) return Preset{preset_text(v->as_object()), v->as_object()};
    return std::nullopt;
}

json::object capture(const json::object& spec_dict) {
    json::object out;
    for (const auto& k : preset_keys())
        if (const json::value* v = spec_dict.if_contains(k)) out[k] = *v;
    return out;
}

namespace {
// Python's ==, for the values a preset holds: numbers (and bools) by value, the rest as JSON
bool py_equal(const json::value& a, const json::value& b) {
    auto number = [](const json::value& v, double& out) {
        if (v.is_int64()) return out = double(v.as_int64()), true;
        if (v.is_uint64()) return out = double(v.as_uint64()), true;
        if (v.is_double()) return out = v.as_double(), true;
        if (v.is_bool()) return out = v.as_bool() ? 1.0 : 0.0, true;
        return false;
    };
    double x, y;
    if (number(a, x) && number(b, y)) return x == y;
    if (a.is_array() && b.is_array()) {              // (a list of fields: in any order)
        const auto &p = a.as_array(), &q = b.as_array();
        return p.size() == q.size() && std::all_of(p.begin(), p.end(), [&](const json::value& x) { return std::find(q.begin(), q.end(), x) != q.end(); });
    }
    return a == b;
}
}  // namespace

std::vector<std::string> apply_preset(json::object& spec_dict, const json::object& settings,
                                      const std::vector<std::string>& planes) {
    std::vector<std::string> changed;
    const json::object known = spec_dict;
    for (const auto& kv : settings) {
        const std::string k(kv.key());
        if (std::find(preset_keys().begin(), preset_keys().end(), k) == preset_keys().end() || !known.contains(k)) continue;
        json::value v = kv.value();
        if (k == "slice_plane" && v.is_string() && v.as_string() == "largest") {
            std::string best;
            long long best_size = -1;
            for (const auto& p : planes) {
                struct stat st {};
                const long long size = ::stat(p.c_str(), &st) == 0 ? (long long)st.st_size : 0;
                if (size > best_size) best = p, best_size = size;     // (max keeps the first of equal sizes)
            }
            v = json::string(best);
        }
        if (!py_equal(known.at(k), v)) {
            spec_dict[k] = v;
            changed.push_back(k);
        }
    }
    return changed;
}

}  // namespace lamina::texts
