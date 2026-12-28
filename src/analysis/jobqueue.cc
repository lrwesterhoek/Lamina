// The launcher's queue without Qt (see jobqueue.h).
#include "jobqueue.h"

#include "fieldset.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "jobs_detail.h"
#include "launcher_text.h"
#include "preset_needs.h"
#include "tng_columns.h"

namespace lamina::jobqueue {

namespace jb = jobs;

bool known_kind(const std::string& kind) {
    if (kind == "voids" || kind == "columns" || kind == "meanfield" || kind == "copies" || kind == "tables" || simjobs::sim_kind(kind)) return true;
    for (const char* k : kKinds)
        if (kind == k) return true;
    return false;
}

namespace {
bool run_kind(const std::string& kind) { return kind == "grids" || kind == "pipeline" || kind == "custom"; }    // (they have Advanced settings)
}  // namespace

bool heavy_kind(const std::string& kind) { return run_kind(kind) || kind == "twin" || kind == "zoom"; }

Built Built::of(const std::string& kind, const json::object& spec) {
    Built b;
    b.kind_ = kind;
    if (kind == "grids") b.run_ = std::make_shared<jb::RunSpec>(jb::RunSpec::from_dict(spec));
    else if (kind == "pipeline") b.run_ = std::make_shared<jb::PipelineSpec>(jb::PipelineSpec::from_dict(spec));
    else if (kind == "custom") b.run_ = std::make_shared<jb::CustomSpec>(jb::CustomSpec::from_dict(spec));
    else if (kind == "data") b.data_ = jb::DataSpec::from_dict(spec);
    else if (kind == "plots") b.plots_ = jb::PlotSpec::from_dict(spec);
    else if (kind == "voids") b.voids_ = VoidsJob::from_dict(spec);
    else if (kind == "columns") b.columns_ = ColumnsJob::from_dict(spec);
    else if (kind == "meanfield") b.meanfield_ = MeanFieldJob::from_dict(spec);
    else if (kind == "copies") b.copies_ = CopiesJob::from_dict(spec);
    else if (kind == "tables") b.tables_ = TablesJob::from_dict(spec);
    else if (simjobs::sim_kind(kind)) b.sim_ = simjobs::from_dict(kind, spec);
    else throw std::invalid_argument("unknown job kind '" + kind + "'");
    return b;
}

std::vector<jb::Coming> will_make(const Built& b) {
    std::vector<jb::Coming> out;
    const auto grids = [&](const jb::JobSpec& s, const std::string& path, const std::vector<int64_t>& snaps, bool slice, const std::string& prefix) {
        const bool ps = s.estimator() == "ps";
        jb::Coming c{path, snaps, {}, ps ? "ps" : "dtfe", ps ? prefix : ""};
        if (std::find(s.fields.begin(), s.fields.end(), "density_a") != s.fields.end()) {
            c.what.insert("grids");
            if (ps) c.what.insert("ps");
        }
        if (slice) c.what.insert("hires");
        if (ps && s.caustics) c.what.insert("caustics");
        out.push_back(c);
    };
    if (b.kind() == "grids") {
        const auto& s = static_cast<const jb::RunSpec&>(*b.run_spec());
        if (!s.is_stack() && !s.plan_only) grids(s, s.sim_path(), s.snapshots, !s.slice_plane.empty(), s.output_prefix);
    } else if (b.kind() == "pipeline") {
        const auto& s = static_cast<const jb::PipelineSpec&>(*b.run_spec());
        for (const auto& sim : s.plan_only ? std::vector<std::string>{} : s.sims) grids(s, jb::sim_dir(sim, s.data_root), s.snapshots, s.slice, s.output_prefix);
    } else if (const jb::DataSpec* d = b.data()) {
        const std::string path = d->sim_path();
        const bool some = !d->snapshots.empty();
        if (some && (d->download_snapshots || d->merge_snapshots)) out.push_back({path, d->snapshots, {"particles"}, "", ""});
        if (some && (d->download_groupcats || d->merge_groupcats)) out.push_back({path, d->snapshots, {"groups", "halos"}, "", ""});
        if (d->download_trees || d->merge_trees) out.push_back({path, {}, {"trees", "halos"}, "", ""});
        if (d->download_ics || d->convert_ics) out.push_back({path, {}, {"ics"}, "", ""});
    }
    return out;
}

std::vector<jb::Coming> will_make(const std::string& kind, const json::value& spec) {
    if ((kind != "data" && kind != "grids" && kind != "pipeline") || !spec.is_object()) return {};
    try {
        return will_make(Built::of(kind, spec.as_object()));
    } catch (const std::exception&) {
        return {};
    }
}

std::vector<jb::Step> Built::steps() const {
    if (kind_ == "grids") return static_cast<const jb::RunSpec&>(*run_).steps();
    if (kind_ == "pipeline") return static_cast<const jb::PipelineSpec&>(*run_).steps();
    if (kind_ == "custom") return static_cast<const jb::CustomSpec&>(*run_).steps();
    if (data_) return data_->steps();
    if (voids_) return voids_->steps();
    if (columns_) return columns_->steps();
    if (meanfield_) return meanfield_->steps();
    if (copies_) return copies_->steps();
    if (tables_) return tables_->steps();
    if (sim_) return sim_->steps();
    return plots_->steps();
}

jb::Problems Built::problems() const {
    if (kind_ == "grids") return static_cast<const jb::RunSpec&>(*run_).problems();
    if (kind_ == "pipeline") return static_cast<const jb::PipelineSpec&>(*run_).problems();
    if (kind_ == "custom") return static_cast<const jb::CustomSpec&>(*run_).problems();
    if (data_) return data_->problems();
    if (voids_) return voids_->problems();
    if (columns_) return columns_->problems();
    if (meanfield_) return meanfield_->problems();
    if (copies_) return copies_->problems();
    if (tables_) return tables_->problems();
    if (sim_) return sim_->problems();
    return plots_->problems();
}

std::string Built::summary() const {
    if (kind_ == "grids") return static_cast<const jb::RunSpec&>(*run_).summary();
    if (kind_ == "pipeline") return static_cast<const jb::PipelineSpec&>(*run_).summary();
    if (kind_ == "custom") return static_cast<const jb::CustomSpec&>(*run_).summary();
    if (data_) return data_->summary();
    if (voids_) return voids_->summary();
    if (columns_) return columns_->summary();
    if (meanfield_) return meanfield_->summary();
    if (copies_) return copies_->summary();
    if (tables_) return tables_->summary();
    if (sim_) return sim_->summary();
    return plots_->summary();
}

json::object Built::to_dict() const {
    if (run_) return run_->to_dict();
    if (data_) return data_->to_dict();
    if (voids_) return voids_->to_dict();
    if (columns_) return columns_->to_dict();
    if (meanfield_) return meanfield_->to_dict();
    if (copies_) return copies_->to_dict();
    if (tables_) return tables_->to_dict();
    if (sim_) return sim_->to_dict();
    return plots_->to_dict();
}

// ---------------------------------------------------------------- VoidsJob
VoidsJob VoidsJob::from_dict(const json::object& d) {
    VoidsJob j;
    auto str = [&](const char* k, std::string& out) {
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_string()) throw std::invalid_argument(std::string("'") + k + "' is not text");
            out = std::string(v->as_string());
        }
    };
    str("data_root", j.data_root);
    str("sim", j.sim);
    str("method", j.method);
    str("prefix", j.prefix);
    str("density", j.density);
    str("cache_dir", j.cache_dir);
    if (const json::value* v = d.if_contains("snap")) {
        if (!v->is_int64() && !v->is_uint64()) throw std::invalid_argument("'snap' is not a whole number");
        j.snap = v->to_number<int64_t>();
    }
    return j;
}

json::object VoidsJob::to_dict() const {
    return {{"data_root", data_root}, {"sim", sim}, {"snap", snap}, {"method", method}, {"prefix", prefix},
            {"density", density}, {"cache_dir", cache_dir}};
}

namespace {
std::string snap3(int64_t n) {
    char b[24];
    std::snprintf(b, sizeof b, "%03lld", static_cast<long long>(n));
    return b;
}
}  // namespace

std::vector<jb::Step> VoidsJob::steps() const {
    std::vector<std::string> argv{jb::places().repo + "/lamina", "voids", density};
    if (!cache_dir.empty()) argv.insert(argv.end(), {"--cache-dir", cache_dir});
    return {jb::Step{"Void catalogue " + sim + " snapshot " + snap3(snap), argv, jb::Env{}, "", ""}};
}

jb::Problems VoidsJob::problems() const {
    jb::Problems out;
    if (!jb::detail::is_file(jb::places().repo + "/lamina")) out.emplace_back("error", "lamina is not built: open Settings");
    if (density.empty() || !jb::detail::is_file(density))
        out.emplace_back("error", "the run's density grid is gone" + (density.empty() ? std::string() : ": " + density));
    return out;
}

std::string VoidsJob::summary() const {
    return "Void catalogue: " + sim + " snapshot " + snap3(snap) + " (" + (method == "dtfe" ? "standard DTFE" : "PS-DTFE") +
           (prefix.empty() ? "" : ", " + prefix) + ")";
}

// ---------------------------------------------------------------- ColumnsJob
ColumnsJob ColumnsJob::from_dict(const json::object& d) {
    ColumnsJob j;
    if (const json::value* v = d.if_contains("path")) {
        if (!v->is_string()) throw std::invalid_argument("'path' is not text");
        j.path = std::string(v->as_string());
    }
    if (const json::value* v = d.if_contains("fields")) {
        if (!v->is_array()) throw std::invalid_argument("'fields' is not a list");
        for (const auto& f : v->as_array()) {
            if (!f.is_string()) throw std::invalid_argument("'fields' holds something other than text");
            j.fields.emplace_back(f.as_string());
        }
    }
    return j;
}

json::object ColumnsJob::to_dict() const {
    json::array f;
    for (const auto& x : fields) f.emplace_back(x);
    return {{"path", path}, {"fields", f}};
}

std::vector<jb::Step> ColumnsJob::steps() const {
    std::vector<std::string> argv{jb::places().repo + "/lamina", "columns", path};
    if (!fields.empty()) {
        argv.emplace_back("--fields");
        argv.insert(argv.end(), fields.begin(), fields.end());
    }
    const auto slash = path.find_last_of('/');
    return {jb::Step{"Column copy of " + (slash == std::string::npos ? path : path.substr(slash + 1)), argv, jb::Env{},
                     "", ""}};
}

jb::Problems ColumnsJob::problems() const {
    jb::Problems out;
    if (!jb::detail::is_file(jb::places().repo + "/lamina")) out.emplace_back("error", "lamina is not built: open Settings");
    if (path.empty() || !jb::detail::is_file(path + "/stack.json"))
        out.emplace_back("error", "the stack is gone" + (path.empty() ? std::string() : ": " + path));
    return out;
}

std::string ColumnsJob::summary() const {
    const auto slash = path.find_last_of('/');
    std::string f;
    for (const auto& x : fields) f += (f.empty() ? "" : ", ") + x;
    return "Column copy: " + (slash == std::string::npos ? path : path.substr(slash + 1)) +
           (f.empty() ? "" : " (" + f + ")");
}

// ---------------------------------------------------------------- MeanFieldJob
MeanFieldJob MeanFieldJob::from_dict(const json::object& d) {
    MeanFieldJob j;
    for (auto [k, out] : {std::pair<const char*, std::string*>{"root", &j.root}, {"title", &j.title}})
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_string()) throw std::invalid_argument(std::string("'") + k + "' is not text");
            *out = std::string(v->as_string());
        }
    if (const json::value* v = d.if_contains("extra")) {
        if (!v->is_string()) throw std::invalid_argument("'extra' is not text");
        j.extra = std::string(v->as_string());
        (void)extra_fields_of(j.extra);              // throws on an unknown option
    }
    if (const json::value* v = d.if_contains("defaults")) {
        if (!v->is_bool()) throw std::invalid_argument("'defaults' is not true or false");
        j.defaults = v->as_bool();
    }
    if (const json::value* v = d.if_contains("tng")) {
        if (!v->is_string()) throw std::invalid_argument("'tng' is not text");
        j.tng = std::string(v->as_string());
        (void)tng_fields_of(j.tng);                  // throws on an unknown field
    }
    return j;
}

json::object MeanFieldJob::to_dict() const {
    json::object d{{"root", root}, {"title", title}};
    if (!extra.empty()) d["extra"] = extra;          // (written only when set: the old dict as before)
    if (!defaults) d["defaults"] = false;
    if (!tng.empty()) d["tng"] = tng;
    return d;
}

std::vector<jb::Step> MeanFieldJob::steps() const {
    const std::string lam = jb::places().repo + "/lamina", name = title.empty() ? root : title;
    std::vector<jb::Step> out;
    if (defaults || !extra.empty()) {
        std::vector<std::string> cmd{lam, "meanfield", root};
        if (!extra.empty()) cmd.insert(cmd.end(), {"--extra", extra});
        if (!defaults) cmd.push_back("--no-defaults");
        out.push_back(jb::Step{"Mean-field grids " + name, cmd, jb::Env{}, "", ""});
    }
    if (!tng.empty()) {
        std::string named = tng;
        std::replace(named.begin(), named.end(), ' ', ',');
        out.push_back(jb::Step{"TNG's own fields " + name, {lam, "tng-fields", root, "--fields", named}, jb::Env{}, "", ""});
    }
    return out;
}

jb::Problems MeanFieldJob::problems() const {
    jb::Problems out;
    if (!jb::detail::is_file(jb::places().repo + "/lamina")) out.emplace_back("error", "lamina is not built: open Settings");
    const auto need = [&](const char* grid, const std::string& suffix) {
        if (root.empty() || !(jb::detail::is_file(root + ".a_" + suffix) || jb::detail::is_file(root + "." + suffix)))
            out.emplace_back("error", std::string("the run's ") + grid + " grid is gone" + (root.empty() ? std::string() : ": " + root));
    };
    if (defaults || !extra.empty()) need("velocity", "vel");
    if (!tng.empty()) need("density", "den");
    return out;
}

std::string MeanFieldJob::summary() const {
    std::string more;
    const bool alone = !defaults && extra.empty() && !tng.empty();
    const auto add = [&](const std::string& label) { more += (!more.empty() ? ", " : alone ? " (" : " (+ ") + label; };
    for (const auto& option : jb::words(extra)) add(texts::extra_label(option));
    for (const auto& field : jb::words(tng)) add(alone ? texts::tng_label(field) : texts::field_label(field, field));
    return (alone ? "TNG's own fields: " : "Mean-field grids: ") + (title.empty() ? root : title) + more + (more.empty() ? "" : ")");
}

CopiesJob CopiesJob::from_dict(const json::object& d) {
    CopiesJob j;
    for (auto [k, out] : {std::pair<const char*, std::string*>{"root", &j.root}, {"title", &j.title}})
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_string()) throw std::invalid_argument(std::string("'") + k + "' is not text");
            *out = std::string(v->as_string());
        }
    for (auto [k, out] : {std::pair<const char*, bool*>{"coarse", &j.coarse}, {"bricks", &j.bricks}})
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_bool()) throw std::invalid_argument(std::string("'") + k + "' is not true or false");
            *out = v->as_bool();
        }
    return j;
}

json::object CopiesJob::to_dict() const {
    return json::object{{"root", root}, {"title", title}, {"coarse", coarse}, {"bricks", bricks}};
}

std::vector<jb::Step> CopiesJob::steps() const {
    const std::string lam = jb::places().repo + "/lamina", name = title.empty() ? root : title;
    std::vector<jb::Step> out;
    if (coarse) out.push_back(jb::Step{"Coarse copies " + name, {lam, "coarse", root}, jb::Env{}, "", ""});
    if (bricks) out.push_back(jb::Step{"Fast-read copies " + name, {lam, "bricks", root, "--keep-free-gb", keep_free_gb()}, jb::Env{}, "", ""});
    return out;
}

jb::Problems CopiesJob::problems() const {
    jb::Problems out;
    if (!jb::detail::is_file(jb::places().repo + "/lamina")) out.emplace_back("error", "lamina is not built: open Settings");
    if (root.empty() || !(jb::detail::is_file(root + ".a_den") || jb::detail::is_file(root + ".den")))
        out.emplace_back("error", "the run's density grid is gone" + (root.empty() ? std::string() : ": " + root));
    if (!coarse && !bricks) out.emplace_back("error", "Choose coarse or fast-read copies");
    return out;
}

std::string CopiesJob::summary() const {
    const std::string what = coarse && bricks ? "Coarse and fast-read copies" : coarse ? "Coarse copies" : "Fast-read copies";
    return what + ": " + (title.empty() ? root : title);
}

TablesJob TablesJob::from_dict(const json::object& d) {
    TablesJob j;
    for (auto [k, out] : {std::pair<const char*, std::string*>{"root", &j.root}, {"title", &j.title}, {"data_root", &j.data_root},
                          {"tables", &j.tables}, {"ics", &j.ics}, {"tess_folder", &j.tess_folder}})
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_string()) throw std::invalid_argument(std::string("'") + k + "' is not text");
            *out = std::string(v->as_string());
        }
    (void)explore::needs::tables_of(j.tables);       // throws on an unknown table
    if (const json::value* v = d.if_contains("tessellation")) {
        if (!v->is_bool()) throw std::invalid_argument("'tessellation' is not true or false");
        j.tessellation = v->as_bool();
    }
    return j;
}

json::object TablesJob::to_dict() const {
    json::object d{{"root", root}, {"title", title}, {"data_root", data_root}, {"tables", tables}};
    if (!ics.empty()) d["ics"] = ics;                // (written only when set)
    if (tessellation) d["tessellation"] = true;
    if (!tess_folder.empty()) d["tess_folder"] = tess_folder;
    return d;
}

std::vector<jb::Step> TablesJob::steps() const {
    const std::string lam = jb::places().repo + "/lamina", name = title.empty() ? root : title;
    std::vector<jb::Step> out;
    if (!tables.empty()) {
        std::vector<std::string> cmd{lam, "explore", "tables", root, "--root", data_root, "--make", tables, "--strict"};
        if (!ics.empty()) cmd.insert(cmd.end(), {"--ics", ics});
        out.push_back(jb::Step{"Tables for Explore " + name, cmd, jb::Env{}, "", ""});
    }
    if (tessellation) {
        std::vector<std::string> cmd{lam, "explore", "keep-tessellation", root, "--root", data_root};
        if (!tess_folder.empty()) cmd.insert(cmd.end(), {"--cache", tess_folder});
        out.push_back(jb::Step{"Tessellation " + name, cmd, jb::Env{}, "", ""});
    }
    return out;
}

jb::Problems TablesJob::problems() const {
    jb::Problems out;
    if (!jb::detail::is_file(jb::places().repo + "/lamina")) out.emplace_back("error", "lamina is not built: open Settings");
    if (root.empty() || !(jb::detail::is_file(root + ".a_den") || jb::detail::is_file(root + ".den")))
        out.emplace_back("error", "the run's density grid is gone" + (root.empty() ? std::string() : ": " + root));
    if (tables.empty() && !tessellation) out.emplace_back("error", "Choose a table");
    return out;
}

std::string TablesJob::summary() const {
    std::string what;
    for (const std::string& t : explore::needs::tables_of(tables)) what += (what.empty() ? "" : ", ") + explore::needs::label_of(t);
    if (tessellation) what += (what.empty() ? "" : ", ") + explore::needs::label_of("tessellation");
    return what + ": " + (title.empty() ? root : title);
}

std::string Built::advanced_text() const { return run_ ? jb::advanced_text(*run_) : ""; }

QueuedJob QueuedJob::of(const Built& b) {
    QueuedJob j;
    j.kind = b.kind();
    j.spec = b.to_dict();
    j.title = b.summary();
    return j;
}

namespace {
// a job class's fields: its default settings' keys (plus 'advanced', which a job without an override does not save)
std::vector<std::string> fields_of(const std::string& kind) {
    std::vector<std::string> out;
    for (const auto& kv : Built::of(kind, json::object{}).to_dict()) out.emplace_back(kv.key());
    if (run_kind(kind)) out.emplace_back("advanced");
    // the keys a dict holds only when set (left out at their defaults, so the default's dict is as before)
    if (kind == "grids" || kind == "pipeline") out.insert(out.end(), {"tess_folder", "brick_grids", "mean_field_grids", "mean_field_extra",
                                                                     "tng_fields", "tables", "stream_twins", "density_weighted"});
    if (kind == "grids") out.emplace_back("plan_only");
    if (kind == "pipeline") out.insert(out.end(), {"snapshots", "own_snapshots", "slice", "maps", "plan_nu"});
    if (kind == "custom") out.insert(out.end(), {"elements", "lattice_sites", "subdivide", "cell_streams", "flat_tets", "tess_folder",
                                                 "keep_tess", "brick_grids", "mean_field_extra", "tables", "stream_twins", "density_weighted", "start_over"});
    if (kind == "meanfield") out.insert(out.end(), {"extra", "defaults", "tng"});
    if (kind == "tables") out.insert(out.end(), {"ics", "tessellation", "tess_folder"});
    return out;
}
const std::vector<std::string>& advanced_keys_of(const std::string& kind) {
    static const std::vector<std::string> grids = jb::RunSpec().advanced_keys(),
                                          pipeline = jb::PipelineSpec().advanced_keys(),
                                          custom = jb::CustomSpec().advanced_keys();
    return kind == "grids" ? grids : kind == "pipeline" ? pipeline : custom;
}
std::string str_field(const json::object& d, const char* k, const std::string& dflt) {
    const json::value* v = d.if_contains(k);
    if (!v) return dflt;
    if (!v->is_string()) throw std::invalid_argument(std::string("'") + k + "' is not text");
    return std::string(v->as_string());
}
}  // namespace

QueuedJob QueuedJob::from_dict(const json::object& d) {
    QueuedJob j;
    if (!d.contains("kind") || !d.contains("spec")) throw std::invalid_argument("a queue entry needs kind and spec");
    j.kind = str_field(d, "kind", "");
    j.spec = d.at("spec");
    j.title = str_field(d, "title", "");
    if (const size_t k = j.title.find(", Fast"); k != std::string::npos) j.title.replace(k, 6, ", Sampled");   // (as older versions wrote it)
    if (const size_t k = j.title.find(" · show only"); k != std::string::npos) j.title.replace(k + 4, 9, "dry run");
    j.state = str_field(d, "state", "waiting");
    j.note = str_field(d, "note", "");
    if (!known_kind(j.kind)) throw std::invalid_argument("unknown job kind '" + j.kind + "'");
    if (j.spec.is_object()) {
        const json::object& raw = j.spec.as_object();
        json::object kept;
        const std::vector<std::string> fields = fields_of(j.kind);
        for (const auto& kv : raw)
            for (const auto& f : fields)
                if (kv.key() == f) kept[kv.key()] = kv.value();
        if (const json::value* adv = kept.if_contains("advanced")) {
            const jb::Advanced a = jb::clean_advanced(*adv, advanced_keys_of(j.kind));
            const json::object ao = jb::advanced_object(a);
            kept.erase("advanced");
            if (!ao.empty()) kept["advanced"] = ao;
        }
        // (what a job queued before these keys meant: a grid run kept its tessellations, an own file's took no steps after
        // it and wrote every stream average)
        if ((j.kind == "grids" || j.kind == "pipeline") && !kept.contains("keep_tess")) kept["keep_tess"] = true;
        if (j.kind == "custom" && !kept.contains("after_steps")) kept["after_steps"] = false, kept["stream_twins"] = "all";
        j.spec = kept;
    }
    if (j.state == "running") {          // the window closed during it: it was stopped
        j.state = "stopped";
        j.note = "interrupted when the window closed";
    }
    return j;
}

json::object QueuedJob::to_dict() const {
    return {{"kind", kind}, {"spec", spec}, {"title", title}, {"state", state}, {"note", note}};
}

Built QueuedJob::build() const {
    if (!spec.is_object()) throw std::invalid_argument("damaged");
    return Built::of(kind, spec.as_object());
}

std::optional<size_t> next_waiting(const std::vector<QueuedJob>& q) {
    for (size_t i = 0; i < q.size(); i++)
        if (q[i].state == "waiting") return i;
    return std::nullopt;
}

std::string state_icon(const std::string& state) {
    if (state == "waiting") return "\xE2\x97\x8B";        // ○
    if (state == "running") return "\xE2\x96\xB6";        // ▶
    if (state == "done") return "\xE2\x9C\x94";           // ✔
    if (state == "failed") return "\xE2\x9C\x96";         // ✖
    if (state == "stopped") return "\xE2\x96\xA0";        // ■
    if (state == "skipped") return "\xE2\xA4\xBC";        // ⤼
    return "?";
}

std::string check_icon(const std::string& level) {
    if (level == "error" || level == "later") return "\xE2\x9C\x96  ";
    if (level == "ok") return "\xE2\x9C\x94  ";
    if (level == "info") return "\xE2\x84\xB9  ";
    if (level == "hint") return "\xE2\x86\x92  ";
    return "\xE2\x9A\xA0  ";                              // warning, and any other level
}

std::string queued_advanced(const QueuedJob& j) {
    if (!j.spec.is_object()) return "";
    const json::value* a = j.spec.as_object().if_contains("advanced");
    if (!a) return "";
    const bool truthy = a->is_object()   ? !a->as_object().empty()
                        : a->is_array()  ? !a->as_array().empty()
                        : a->is_string() ? !a->as_string().empty()
                        : a->is_bool()   ? a->as_bool()
                        : a->is_number() ? a->to_number<double>() != 0.0
                                         : false;
    if (!truthy) return "";
    try {
        return j.build().advanced_text();
    } catch (const std::exception&) {
        return "";
    }
}

std::string queue_line(const QueuedJob& j, size_t k) {
    return state_icon(j.state) + "  " + std::to_string(k) + ". " + j.title + (j.note.empty() ? "" : "   (" + j.note + ")");
}

std::string queue_tip(const QueuedJob& j) {
    return queued_advanced(j);
}

std::string queue_detail(const QueuedJob& j, const std::vector<jb::Coming>& before) {
    std::vector<std::string> text{j.title, "State: " + j.state + (j.note.empty() ? "" : " (" + j.note + ")")};
    try {
        Built b = j.build();
        b.expect(before);
        const std::string script = jb::script_text(b.steps());
        text.emplace_back("");
        text.emplace_back("Commands:");
        text.push_back(script.empty() ? "(none: nothing left to do)" : script);
        const jb::Problems ps = b.problems();
        if (!ps.empty()) {
            text.emplace_back("");
            text.emplace_back("Checks:");
            for (const auto& [lv, m] : ps) {
                std::string icon = check_icon(lv);
                while (!icon.empty() && icon.back() == ' ') icon.pop_back();
                text.push_back(icon + " " + m);
            }
        }
    } catch (const std::exception& e) {
        text.push_back(std::string("unreadable settings: ") + e.what());
    }
    std::string out;
    for (size_t i = 0; i < text.size(); i++) out += (i ? "\n" : "") + text[i];
    return out;
}

std::string state_counts(const std::vector<QueuedJob>& q) {
    std::vector<std::pair<std::string, int>> c;
    for (const auto& j : q) {
        bool found = false;
        for (auto& kv : c)
            if (kv.first == j.state) {
                kv.second++;
                found = true;
            }
        if (!found) c.emplace_back(j.state, 1);
    }
    std::string out;
    for (size_t i = 0; i < c.size(); i++) out += (i ? ", " : "") + std::to_string(c[i].second) + " " + c[i].first;
    return out;
}

std::vector<QueuedJob> restore(const json::value& saved) {
    std::vector<QueuedJob> out;
    if (!saved.is_array()) return out;
    for (const auto& v : saved.as_array()) {
        if (!v.is_object()) continue;
        try {
            out.push_back(QueuedJob::from_dict(v.as_object()));
        } catch (const std::exception&) {
            // a job from an incompatible older version
        }
    }
    return out;
}

json::array save(const std::vector<QueuedJob>& q) {
    json::array a;
    for (const auto& j : q) a.push_back(j.to_dict());
    return a;
}

}  // namespace lamina::jobqueue
