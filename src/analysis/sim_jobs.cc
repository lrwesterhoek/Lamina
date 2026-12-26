// The simulation windows' jobs (see sim_jobs.h).
#include "sim_jobs.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

#include "jobs_detail.h"
#include "proc.h"
#include "run_layout.h"
#include "runlog.h"
#include "set_model.h"
#include "twin_ics.h"
#include "twin_presets.h"
#include "util.h"

namespace lamina::simjobs {

namespace fs = std::filesystem;

namespace {

std::string lamina_program() { return jobs::places().repo + "/lamina"; }

std::string folder_path(const std::string& p) {
    std::string s = runlog::expand_user(p);
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

std::optional<json::object> settings_file(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return std::nullopt;
    const auto v = read_json_file(p.generic_string());
    if (!v || !v->is_object()) return std::nullopt;
    return v->as_object();
}

std::string text_in(const json::object& o, const char* key) {
    const json::value* v = o.if_contains(key);
    return v && v->is_string() ? std::string(v->as_string()) : "";
}
double number_in(const json::object& o, const char* key, double none) {
    const json::value* v = o.if_contains(key);
    return v && v->is_number() ? v->to_number<double>() : none;
}
std::vector<double> numbers_in(const json::object& o, const char* key) {
    std::vector<double> out;
    if (const json::value* v = o.if_contains(key); v && v->is_array())
        for (const auto& x : v->as_array())
            if (x.is_number()) out.push_back(x.to_number<double>());
    return out;
}
constexpr double kStart = 127;                              // where lamina twin's runs start
std::string short_number(double v) {
    return v == std::floor(v) && std::fabs(v) < 1e15 ? std::to_string(int64_t(v)) : py_float_repr(v);     // (nothing rounded)
}
std::string join(const std::vector<double>& v, const char* with = ",") {
    std::string out;
    for (double x : v) out += (out.empty() ? "" : with) + short_number(x);
    return out;
}
std::string running_words(const RunState& st, const std::string& where = "this folder") { return "A simulation is running in " + where + " (" + st.by + "): wait, or choose another folder"; }
// the window and the run panel start programs in folders of their own: "myrun" would be another place for each
bool whole_path(const std::string& p) { return p.empty() || fs::path(p).is_absolute(); }
const std::string kWholePath = "Give the folder's full path: ";
std::string plural(int n, const std::string& one) { return std::to_string(n) + " " + one + (n == 1 ? "" : "s"); }

// a job's settings from a dict: an absent key keeps the default, a value of another type is refused
struct Reader {
    const json::object& d;
    void operator()(const char* k, std::string& out) const {
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_string()) throw std::invalid_argument(std::string("'") + k + "' is not text");
            out = std::string(v->as_string());
        }
    }
    void operator()(const char* k, int& out) const {
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_int64() && !v->is_uint64()) throw std::invalid_argument(std::string("'") + k + "' is not a whole number");
            out = v->to_number<int>();
        }
    }
    void operator()(const char* k, bool& out) const {
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_bool()) throw std::invalid_argument(std::string("'") + k + "' is not true or false");
            out = v->as_bool();
        }
    }
};

const char* code_name(const std::string& code) {
    return code == "tree" ? "the tree code" : code == "gadget4" ? "Gadget-4" : "the particle mesh";
}

// 'lamina twin <folder>' for the universe of its twin.json: the box, the seed, the particles, the cosmology; empty
// without one. More than kPlainArgv words: not a usual box with its own seed.
constexpr size_t kPlainArgv = 7;
std::vector<std::string> own_argv(const std::string& lamina, const std::string& folder, const std::optional<json::object>& o) {
    if (!o) return {};
    const std::string sim = text_in(*o, "sim");
    const double n = number_in(*o, "particles", 0), box = number_in(*o, "box_mpc_h", 0), seed = number_in(*o, "seed", 0);
    if (sim.empty() || !(n > 0)) return {};
    std::vector<std::string> a = {lamina, "twin", folder, "--sim", sim, "--particles", short_number(n)};
    if (sim == "custom") a.insert(a.end(), {"--box", short_number(box), "--seed", std::to_string(long(seed))});
    else if (const TwinPreset* p = twin_preset(sim); p && seed > 0 && long(seed) != p->seed) a.insert(a.end(), {"--seed", std::to_string(long(seed))});
    if (const json::value* v = o->if_contains("inverted"); v && v->is_bool() && v->as_bool()) a.push_back("--invert");
    if (const json::value* v = o->if_contains("cosmology"); v && v->is_object()) {
        const json::object& c = v->as_object();
        const double om = number_in(c, "Omega_m", kTwinOmegaM), s8 = number_in(c, "sigma_8", kTwinSigma8);
        if (om != kTwinOmegaM) a.insert(a.end(), {"--omega-m", short_number(om)});
        if (s8 != kTwinSigma8) a.insert(a.end(), {"--sigma-8", short_number(s8)});
        const double w0 = number_in(c, "w0", -1), wa = number_in(c, "wa", 0);
        if (number_in(c, "Omega_L", 1) == 0) a.push_back("--no-dark-energy");
        else if (w0 != -1 || wa != 0) a.insert(a.end(), {"--w0", short_number(w0), "--wa", short_number(wa)});
    }
    return a;
}

// '... --continue': the options that the stopped run was made with (the program refuses others)
std::vector<std::string> continue_argv(const std::string& lamina, const std::string& folder, const RunState& st) {
    std::vector<std::string> a = own_argv(lamina, folder, settings_file(fs::path(folder) / "twin.json"));
    if (a.empty()) return a;
    a.insert(a.end(), {"--code", st.code});
    // (a restart file knows its own outputs; a run that goes on from its last snapshot is told the ones it was to write)
    if (!fs::exists(fs::path(folder) / st.code / "restart.hdf5") && !st.redshifts.empty()) a.push_back("--redshifts=" + join(st.redshifts));
    a.push_back("--continue");
    return a;
}

void add_redshifts(std::vector<std::string>& a, const std::string& z) {
    if (z[0] == '-') a.push_back("--redshifts=" + z);              // (else read as an option of its own)
    else a.insert(a.end(), {"--redshifts", z});
}

}  // namespace

bool program_found(const std::string& p) {
    return !p.empty() && !which(runlog::expand_user(p)).empty();
}

std::vector<std::string> run_snapshots(const std::string& folder) {
    std::vector<std::string> out;
    std::error_code ec;
    const fs::path dir = fs::path(folder_path(folder)) / "output";
    if (folder.empty() || !fs::is_directory(dir, ec)) return out;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (e.is_regular_file(ec) && n.rfind("snapshot_", 0) == 0 && n.size() > 5 && n.compare(n.size() - 5, 5, ".hdf5") == 0)
            out.push_back(e.path().generic_string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

RunState run_state(const std::string& folder) {
    RunState s;
    if (folder.empty()) return s;
    const fs::path root = folder_path(folder);
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return s;
    const std::string by = runs::running_in(root.string());
    for (const char* kind : {"twin", "zoom"})
        if (const auto o = settings_file(root / (std::string(kind) + ".json"))) {
            s.redshifts = numbers_in(*o, "redshifts");
            std::sort(s.redshifts.begin(), s.redshifts.end(), std::greater<double>());
            s.made_with = text_in(*o, "code");
            s.kind = kind;
        }
    s.wanted = int(s.redshifts.size());
    s.there = int(run_snapshots(folder).size());
    if (!by.empty()) {
        s.what = RunState::running;
        s.by = by;
        return s;
    }
    if (s.kind.empty()) {                    // (nothing says what they are, or how it was run)
        if (s.there) s.what = RunState::stopped;
        return s;
    }
    for (const char* code : {"pm", "tree"})
        if (fs::exists(root / code / "restart.hdf5", ec)) {
            s.what = RunState::stopped;
            s.code = code;
            return s;
        }
    if (s.there && s.there >= s.wanted) {
        s.what = RunState::finished;
    } else if (s.kind == "zoom") {       // (from its initial conditions, which were whole before its settings were written)
        const bool on = s.made_with != "gadget4" && fs::exists(root / "ics" / "ics.hdf5", ec);
        if (on || s.there) s.what = RunState::stopped;
        if (on) s.code = "tree";
    } else if (s.made_with == "gadget4" && fs::is_directory(root / "output" / "restartfiles", ec)) {
        s.what = RunState::stopped;
        s.code = s.made_with;
    } else if (s.there) {
        s.what = RunState::stopped;      // (a particle-mesh run goes on from the snapshot)
        s.code = s.made_with == "pm" ? "pm" : "";
    }
    return s;
}

std::string folder_kind(const std::string& folder) {
    if (folder.empty()) return "";
    std::error_code ec;
    for (const char* kind : {"set", "zoom", "quijote", "twin"})
        if (fs::exists(fs::path(folder_path(folder)) / (std::string(kind) + ".json"), ec)) return kind;
    return "";
}

bool sim_kind(const std::string& kind) { return kind == "twin" || kind == "zoom" || kind == "quijote"; }

std::shared_ptr<SimJob> from_dict(const std::string& kind, const json::object& d) {
    if (kind == "twin") return std::make_shared<TwinSettings>(TwinSettings::from_dict(d));
    if (kind == "zoom") return std::make_shared<ZoomSettings>(ZoomSettings::from_dict(d));
    if (kind == "quijote") return std::make_shared<QuijoteSettings>(QuijoteSettings::from_dict(d));
    throw std::invalid_argument("unknown job kind '" + kind + "'");
}

namespace {
// the numbers between commas or spaces ("1, 0.5" and "1 0.5"); an empty word where two commas have nothing between them
std::vector<std::string> redshift_words(const std::string& text) {
    std::vector<std::string> out(1);
    bool space = false;
    for (char c : text) {
        if (c == ',') {
            out.emplace_back();
            space = false;
        } else if (c == ' ' || c == '\t') {
            space = !out.back().empty();
        } else {
            if (space) out.emplace_back();
            space = false;
            out.back() += c;
        }
    }
    return out;
}
}  // namespace

std::vector<double> redshift_list(const std::string& text, double start) {
    std::vector<double> out;
    for (const std::string& word : redshift_words(text)) {
        if (word.empty()) throw std::invalid_argument("Separate the redshifts with commas, such as 0, 0.5, 1");
        char* end = nullptr;
        const double z = std::strtod(word.c_str(), &end);
        if (*end || !std::isfinite(z)) throw std::invalid_argument("'" + word + "' is not a redshift");
        if (z < -0.99) throw std::invalid_argument("Redshift " + word + " is too low: the lowest is -0.99");
        if (start > 0 && z >= start) throw std::invalid_argument("Redshift " + word + " is too high: the run starts at z = " + short_number(start));
        out.push_back(z);
    }
    return out;
}

std::string redshift_arg(const std::string& text) {
    std::string z;
    const auto words = redshift_words(text);
    for (size_t i = 0; i < words.size(); ++i) z += (i ? "," : "") + words[i];
    return z.empty() ? "0" : z;
}

// ---------------------------------------------------------------- twins, 1 Gpc boxes and box sets
std::vector<std::string> TwinSettings::argv(const std::string& lamina) const {
    const std::string z = redshift_arg(redshifts);
    std::vector<std::string> a;
    if (const auto own = settings_waiting(); own) {                // (its settings are there: the ones this window does not show are kept)
        a = own_argv(lamina, folder_path(folder), own);
        a.insert(a.end(), {"--zstart", short_number(number_in(*own, "zstart", 127)), "--lpt", short_number(number_in(*own, "lpt_order", 2)), "--transfer",
                           own->contains("transfer") ? text_in(*own, "transfer") : "CLASS"});
        if (text_in(*own, "code") == code) {
            auto keep_number = [&](const char* option, const char* key) {
                if (own->contains(key)) a.insert(a.end(), {option, short_number(number_in(*own, key, 0))});
            };
            keep_number("--pm-factor", "pm_factor");
            if (code == "pm") {
                keep_number("--pm-steps", "pm_steps");
                if (const json::value* v = own->if_contains("compact_snapshots"); v && v->is_bool() && !v->as_bool()) a.push_back("--full-snapshots");
            } else {
                keep_number("--softening", "softening");
                if (own->contains("accuracy")) a.insert(a.end(), {"--accuracy", text_in(*own, "accuracy")});
            }
            if (code == "gadget4") {
                keep_number("--rcut", "rcut");
                if (own->contains("timesplit")) a.insert(a.end(), {"--timesplit", text_in(*own, "timesplit")});
            }
        }
    } else {
        a = {lamina, set() ? "box-set" : "twin", folder_path(folder)};
        if (set()) a.insert(a.end(), {"--boxes", std::to_string(boxes)});
        if (sim != "custom") a.insert(a.end(), {"--sim", sim});    // (a set of a size of its own keeps it in its settings)
        a.insert(a.end(), {"--particles", std::to_string(particles)});
    }
    add_redshifts(a, z);
    if (set()) {
        if (grid > 0) a.insert(a.end(), {"--grid", std::to_string(grid)});
        if (!keep.empty()) a.insert(a.end(), {"--keep", keep});
    } else {
        if (!check.empty()) a.insert(a.end(), {"--check", runlog::expand_user(check)});
        if (ics_only) a.push_back("--ics-only");
        a.insert(a.end(), {"--code", code});                       // (its default is not the same for every box)
    }
    if (!monofonic.empty() && monofonic != "monofonIC") a.insert(a.end(), {"--monofonic", runlog::expand_user(monofonic)});
    if (!set() && code == "gadget4") add_gadget(a);
    return a;
}

std::string TwinSettings::pair_folder() const { return folder_path(folder) + "-no-dark-energy"; }

std::vector<std::string> TwinSettings::pair_argv(const std::string& lamina) const {
    std::vector<std::string> a = {lamina, "box-set", pair_folder(), "--pair", folder_path(folder), "--no-dark-energy", "--boxes",
                                  std::to_string(std::max(boxes, set_state(folder).boxes))};
    std::string left = keep;                                       // ("": its own choice, else as the first set has it)
    if (const auto had = settings_in(folder); left.empty() && had && had->set() && !set_state(pair_folder()).boxes) left = had->keep;
    if (!left.empty()) a.insert(a.end(), {"--keep", left});
    if (!monofonic.empty() && monofonic != "monofonIC") a.insert(a.end(), {"--monofonic", runlog::expand_user(monofonic)});
    return a;
}

std::string TwinSettings::figures_folder() const { return paired() && set_state(pair_folder()).done ? pair_folder() : run_folder(); }

std::string TwinSettings::pair_problem() const {
    SetModel without;
    without.dark_energy = false;
    const std::string at = pair_folder(), kind = folder_kind(at);
    if (const RunState st = run_state(at); st.what == RunState::running) return running_words(st, at);
    if (!kind.empty() && kind != "set") return "Another simulation is in " + at + ": choose another folder";
    if (const auto pair = settings_file(fs::path(at) / "set.json"); pair && kind == "set") {
        const auto had = settings_in(at), first = settings_in(folder);
        bool same = had && had->universe == without.words() && had->sim == sim && had->particles == particles && (!grid || had->grid == grid);
        if (const auto own = settings_file(fs::path(folder_path(folder)) / "set.json"); own && first && first->set())
            for (const char* k : {"box_mpc_h", "pm_steps", "grid", "smooth_mpc"}) {
                const json::value *a = own->if_contains(k), *b = pair->if_contains(k);
                same = same && (!a || !b || *a == *b);
            }
        if (!same) return "The set in " + at + " is not of these boxes: choose another folder";
    }
    // the redshifts at which it has grown as far: its tables are named by them
    try {
        std::vector<long> names;
        for (double z : redshift_list(redshift_arg(redshifts)))
            if (const auto there = without.redshift_of_growth(SetModel().growth(z)); there) {
                const long name = std::lround(100 * *there);
                if (std::find(names.begin(), names.end(), name) != names.end()) return "Without dark energy two of these redshifts are less than 0.01 apart: choose others";
                names.push_back(name);
            }
    } catch (const std::invalid_argument&) {          // (a mistake of its own)
    }
    return "";
}

void TwinSettings::add_gadget(std::vector<std::string>& a) const {
    if (!gadget.empty() && gadget != "Gadget4") a.insert(a.end(), {"--gadget4", runlog::expand_user(gadget)});
}

std::string TwinSettings::run_folder() const { return folder_path(folder); }

bool TwinSettings::goes_on() const {
    if (set() || ics_only) return false;
    const RunState st = run_state(folder);
    return st.kind == "twin" && st.what == RunState::stopped && st.code == code;
}

std::optional<json::object> TwinSettings::settings_waiting() const {
    if (set()) return std::nullopt;
    const RunState st = run_state(folder);
    if (st.kind != "twin" || st.what != RunState::none) return std::nullopt;
    auto o = settings_file(fs::path(folder_path(folder)) / "twin.json");
    if (o && (text_in(*o, "sim") != sim || number_in(*o, "particles", 0) != particles)) return std::nullopt;
    return o;
}

bool TwinSettings::ics_made() const {
    const auto own = settings_waiting();
    if (!own) return false;
    const json::value* v = own->if_contains("compact_snapshots");
    const bool full = text_in(*own, "code") == code && v && v->is_bool() && !v->as_bool();       // (as argv has it)
    return !twin_ics::made_earlier(folder_path(folder), *own, twin_ics::form_for(code, full)).empty();
}

double TwinSettings::start() const {
    const auto own = settings_waiting();
    return own ? number_in(*own, "zstart", kStart) : kStart;
}

int begun(const std::string& folder) {
    std::error_code ec;
    const fs::path root = folder_path(folder);
    if (folder.empty()) return 0;
    for (const char* code : {"pm", "tree", "gadget4"})
        if (fs::exists(root / code / "run.log", ec)) return 2;
    return fs::exists(root / "ics" / "ics.hdf5", ec) ? 1 : 0;
}

std::string own_words(const std::string& folder, const std::string& code) {
    const auto o = settings_file(fs::path(folder_path(folder)) / "twin.json");
    std::string out;
    auto add = [&](const std::string& w) { out += (out.empty() ? "" : ", ") + w; };
    // (what own_argv adds to the box's name and its particles)
    const auto a = own_argv("", "", o);
    for (size_t i = kPlainArgv; i < a.size(); ++i) {
        if (a[i] == "--box") add("a box of " + a[++i] + " Mpc/h");
        else if (a[i] == "--seed") add("seed " + a[++i]);
        else if (a[i] == "--invert") add("the initial field's sign flipped");
        else if (a[i] == "--omega-m") add("Omega_m = " + a[++i]);
        else if (a[i] == "--sigma-8") add("sigma_8 = " + a[++i]);
        else if (a[i] == "--no-dark-energy") add("no dark energy");
        else if (a[i] == "--w0" || a[i] == "--wa") add(a[i].substr(2) + " = " + a[i + 1]), ++i;
    }
    if (o && text_in(*o, "code") == "pm" && (code.empty() || code == "pm") && o->contains("pm_steps")) add(plural(int(number_in(*o, "pm_steps", 0)), "step"));
    return out;
}

json::object TwinSettings::to_dict() const {
    return {{"sim", sim}, {"particles", particles}, {"folder", folder}, {"redshifts", redshifts}, {"code", set() ? "pm" : code}, {"boxes", boxes},
            {"keep", keep}, {"grid", grid}, {"no_dark_energy", paired()}, {"check", check}, {"ics_only", ics_only}, {"monofonic", monofonic}, {"gadget", gadget}};
}

TwinSettings TwinSettings::from_dict(const json::object& d) {
    TwinSettings t;
    const Reader get{d};
    get("sim", t.sim), get("folder", t.folder), get("redshifts", t.redshifts), get("code", t.code), get("keep", t.keep);
    get("check", t.check), get("monofonic", t.monofonic), get("gadget", t.gadget);
    get("particles", t.particles), get("boxes", t.boxes), get("grid", t.grid);
    get("ics_only", t.ics_only), get("no_dark_energy", t.no_dark_energy);
    return t;
}

namespace {
// "TNG300", "1 Gpc", and "103 Mpc" for a size of its own
std::string box_word(const TwinSettings& t) {
    if (t.sim != "custom") return t.sim == "Gpc" ? "1 Gpc" : t.sim;
    double mpc = t.box_mpc;
    if (!(mpc > 0))
        if (const auto own = settings_in(t.folder)) mpc = own->box_mpc;
    char b[48];
    std::snprintf(b, sizeof b, "%.4g Mpc", mpc);
    return mpc > 0 ? b : "its own size";
}
std::string set_boxes(const TwinSettings& t) { return "boxes of " + box_word(t) + (t.sim == "Gpc" || t.sim == "custom" ? "" : "'s size"); }
std::string run_words(const TwinSettings& t) { return t.sim == "Gpc" ? "1 Gpc box" : t.sim == "custom" ? "Box of " + box_word(t) : "Twin of " + t.sim; }
const std::string kCubed = "\xC2\xB3 particles";
}  // namespace

std::string TwinSettings::summary() const {
    const std::string n = std::to_string(particles) + kCubed;
    if (set()) return "Box set: " + std::to_string(std::max(boxes, set_state(folder).boxes)) + " " + set_boxes(*this) + ", " + n + " each" +
                      (paired() ? ", with and without dark energy" : "");
    return run_words(*this) + ", " + n + (ics_only ? " (initial conditions only)" : "");
}

std::vector<jobs::Step> TwinSettings::steps() const {
    const std::string to = run_folder(), lamina = lamina_program();
    std::vector<std::string> a = argv(lamina);
    const bool on = goes_on();
    if (on) {
        if (const auto own = continue_argv(lamina, to, run_state(folder)); !own.empty()) {
            a = own;
            if (code == "gadget4") add_gadget(a);
        } else {
            a.push_back("--continue");
        }
    }
    std::vector<jobs::Step> s = {jobs::Step{set() ? "create the set's folder" : "create the run's folder", {"mkdir", "-p", to}, jobs::Env{}, "", ""},
                                 jobs::Step{summary() + (on ? ", continued" : ""), a, jobs::Env{}, to + (set() ? "/set.runlog" : "/twin.runlog"), ""}};
    if (paired()) {
        s[0].argv.push_back(pair_folder());
        if (keep.empty() && !to_do(*this).own) s[0].argv.erase(s[0].argv.begin() + 2), s.pop_back();       // (the first set is left as it is)
        s.push_back(jobs::Step{"the same boxes without dark energy", pair_argv(lamina), jobs::Env{}, pair_folder() + "/set.runlog", ""});
    }
    return s;
}

std::optional<TwinSettings> settings_in(const std::string& folder) {
    if (folder.empty()) return std::nullopt;
    const fs::path root = folder_path(folder);
    const auto set = settings_file(root / "set.json"), run = set ? std::nullopt : settings_file(root / "twin.json");
    const json::object* o = set ? &*set : run ? &*run : nullptr;
    if (!o || (set && text_in(*o, "made_by") != "lamina box-set")) return std::nullopt;
    TwinSettings t;
    t.folder = folder;
    t.sim = text_in(*o, "sim");
    t.particles = int(number_in(*o, "particles", 0));
    const json::value* c = o->if_contains("cosmology");
    t.box_mpc = number_in(*o, "box_mpc_h", 0) / (c && c->is_object() ? number_in(c->as_object(), "h", 0.6774) : 0.6774);
    t.redshifts = join(numbers_in(*o, "redshifts"), ", ");
    if (set) {
        t.universe = SetModel::from(c ? c->if_object() : nullptr).words();
        if (const std::string k = text_in(*o, "keep"); !k.empty()) t.keep = k;
        t.grid = int(number_in(*o, "grid", 0));
        const json::value* v = o->if_contains("seeds");
        t.boxes = std::max(2, v && v->is_array() ? int(v->as_array().size()) : 2);
    } else if (const std::string c = text_in(*o, "code"); !c.empty()) {
        t.code = c;
    }
    return t;
}

SetState set_state(const std::string& folder) {
    SetState s;
    const fs::path root = folder_path(folder);
    const auto o = settings_file(root / "set.json");
    if (!o || text_in(*o, "made_by") != "lamina box-set") return s;
    const auto z = numbers_in(*o, "redshifts"), smooth = numbers_in(*o, "smooth_mpc");
    for (double seed : numbers_in(*o, "seeds")) {
        s.boxes++;
        s.done += !z.empty() && !smooth.empty() && runs::box_done((root / ("box-" + std::to_string(long(seed)))).generic_string(), z, smooth, number_in(*o, "multistream_mpc", 0) > 0);
    }
    return s;
}

ToDo to_do(const TwinSettings& t) {
    const SetState own = set_state(t.folder);
    const int wanted = std::max(t.boxes, own.boxes);
    return {wanted - own.done, t.paired() ? std::max(0, wanted - set_state(t.pair_folder()).done) : 0};
}

int keep_level(const std::string& keep) { return keep == "tables" ? 0 : keep == "snapshots" ? 1 : keep == "grids" ? 2 : 3; }

std::string TwinSettings::folder_problem() const {
    const std::string to = run_folder(), kind = folder_kind(to);
    const auto had = settings_in(to);
    if (!whole_path(to)) return kWholePath + folder;
    const RunState st = run_state(folder);
    if (st.what == RunState::running) return running_words(st);
    if (set()) {
        if (kind == "twin" || kind == "zoom" || kind == "quijote") return "This folder holds another simulation: choose another folder";
        if (paired()) {
            if (had && !had->universe.empty()) return "This set is in another universe already (" + had->universe + "): choose another folder";
            if (const std::string s = pair_problem(); !s.empty()) return s;
        }
        if (!had || !had->set()) return "";
        std::string other;
        auto differs = [&](const std::string& what) { other += (other.empty() ? "" : ", ") + what; };
        if (had->sim != sim) differs(set_boxes(*had));
        if (had->particles && had->particles != particles) differs(std::to_string(had->particles) + kCubed);
        if (had->grid && grid && had->grid != grid) differs("a " + std::to_string(had->grid) + "\xC2\xB3 density grid");
        try {
            std::vector<double> a = redshift_list(had->redshifts);
            if (!a.empty() && *std::max_element(a.begin(), a.end()) >= kStart) return "";   // (no box of it could be made)
            std::vector<double> b = redshift_list(redshift_arg(redshifts));
            std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
            b.erase(std::unique(b.begin(), b.end()), b.end());
            if (a != b) differs("z = " + had->redshifts);
        } catch (const std::invalid_argument&) {          // (a mistake of its own)
        }
        return other.empty() ? "" : "This set was started with " + other + ": choose the same, or another folder";
    }
    if (kind == "set") return "This folder holds a box set: choose Box set, or another folder";
    if (kind == "zoom" || kind == "quijote") return "This folder holds another simulation: choose another folder";
    if (st.what == RunState::finished) return "This run is finished (" + plural(st.there, "snapshot") + "): choose another folder";
    if (st.what == RunState::stopped && st.code.empty())
        return st.wanted ? "This folder has " + std::to_string(st.there) + " of " + plural(st.wanted, "snapshot") + " of a run that cannot go on: choose another folder"
                         : "This folder has " + plural(st.there, "snapshot") + " of an unknown run: choose another folder";
    if (had && had->sim != "custom" && (had->sim == "Gpc") != (sim == "Gpc"))
        return "This folder holds a " + (had->sim == "Gpc" ? "1 Gpc box" : "twin of " + had->sim) + ": choose that, or another folder";
    if (st.what == RunState::stopped) {
        if (ics_only) return "This folder holds a stopped run: choose another folder";
        if (had && had->particles && (had->sim != sim || had->particles != particles))
            return "The stopped run in this folder is another (" + run_words(*had) + ", " + std::to_string(had->particles) + kCubed + "): choose the same, or another folder";
        if (st.code != code) return std::string("The stopped run in this folder uses ") + code_name(st.code) + ": choose that, or another folder";
    } else if (had && st.kind == "twin" && !had->code.empty() && had->code != "pm" && had->code != "tree" && had->code != "gadget4") {
        return "This folder's settings are for " + std::string(had->code == "swift" ? "SWIFT" : had->code) + ": choose another folder";
    } else if (had && !settings_waiting()) {
        // (settings that this window can write again are no loss)
        const auto o = settings_file(fs::path(to) / "twin.json");
        const double z0 = o ? number_in(*o, "zstart", 127) : 127;
        const bool plain = own_argv("", "", o).size() <= kPlainArgv && z0 == 127 && (!o || (number_in(*o, "lpt_order", 2) == 2 && number_in(*o, "pm_steps", 80) == 80 &&
                                                                                             (!o->contains("transfer") || text_in(*o, "transfer") == "CLASS")));
        if (!plain) {
            const std::string words = own_words(to);
            return "This folder holds another run's settings (" + run_words(*had) + ", " + std::to_string(had->particles) + kCubed + (words.empty() ? "" : ", " + words) +
                   "): choose the same, or another folder";
        }
    }
    return "";
}

jobs::Problems TwinSettings::problems() const {
    jobs::Problems out;
    auto error = [&](const std::string& s) { out.emplace_back("error", s); };
    if (run_folder().empty()) return {{"hint", "Choose the folder for the run"}};
    if (const std::string s = folder_problem(); !s.empty()) error(s);
    const bool on = goes_on();
    if (!on && !program_found(monofonic) && !ics_made())
        error("monofonIC was not found: install it (bitbucket.org/ohahn/monofonic) or choose its file");
    if (!set() && !ics_only && code == "gadget4") {
        if (!program_found(gadget)) error("Gadget-4 was not found: build it, or choose its file");
        else if (which("mpirun").empty() && which("srun").empty()) error("mpirun was not found: Gadget-4 needs Open MPI");
    }
    if (on) return out;
    try {
        redshift_list(redshift_arg(redshifts), start());
    } catch (const std::invalid_argument& e) {
        error(e.what());
    }
    std::error_code ec;
    if (!check.empty() && !set() && !fs::exists(runlog::expand_user(check), ec)) error("No file to check against: " + check);
    return out;
}

// ---------------------------------------------------------------- a zoom on a cluster
std::string zoom_folder_default(const std::string& twin, int halo, int refine) {
    const std::string t = twin.substr(0, twin.find_last_not_of('/') + 1);
    return t + "-zoom-halo" + std::to_string(halo) + "-" + std::to_string(refine) + "x";
}

std::vector<std::shared_ptr<runs::Run>> zoom_parents(const std::string& data_root) {
    std::vector<std::shared_ptr<runs::Run>> out;
    std::error_code ec, no;
    if (data_root.empty()) return out;
    for (const auto& box : fs::directory_iterator(folder_path(data_root), ec)) {
        if (!box.is_directory(no) || box.path().filename().generic_string()[0] == '.') continue;
        for (const auto& e : fs::directory_iterator(box.path(), no)) {
            const fs::path d = e.path();
            if (!fs::is_regular_file(d / "twin.json", no) || !fs::is_regular_file(d / "ics" / "ics.hdf5", no)) continue;
            if (run_state(d.generic_string()).what != RunState::finished) continue;
            if (auto r = runs::read_run(d.generic_string())) out.push_back(std::move(r));
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return runs::run_less(*a, *b); });
    return out;
}

std::string cluster_snapshot(const std::string& twin) {
    const auto snaps = run_snapshots(twin);
    if (snaps.empty()) return "";
    size_t at = snaps.size() - 1;              // (a run can go past z = 0)
    if (const auto z = run_state(twin).redshifts; z.size() == snaps.size())
        for (size_t i = 0; i < z.size(); i++)
            if (std::fabs(std::log(1 + z[i])) < std::fabs(std::log(1 + z[at]))) at = i;
    return snaps[at];
}

bool clusters_known(const std::string& twin) {
    const std::string snap = cluster_snapshot(twin);
    if (snap.empty()) return false;
    const std::string stem = fs::path(snap).stem().generic_string();
    const auto o = settings_file(fs::path(folder_path(twin)) / ("clusters_" + stem.substr(stem.rfind('_') + 1) + ".json"));
    if (!o || text_in(*o, "snapshot_stamp") != cache_file_stamp(snap)) return false;
    const json::value* l = o->if_contains("clusters");
    const double asked = number_in(*o, "asked_for", 0);
    return l && l->is_array() && (asked >= kZoomClusters || double(l->as_array().size()) < asked);
}

std::vector<std::string> ZoomSettings::argv(const std::string& lamina) const {
    std::vector<std::string> a = {lamina, "zoom", folder_path(twin), "--halo", std::to_string(halo), "--number", std::to_string(kZoomClusters),
                                  "--refine", std::to_string(refine)};
    if (snapshot >= 0) a.insert(a.end(), {"--snapshot", std::to_string(snapshot)});
    const std::string z = redshift_arg(redshifts);
    add_redshifts(a, z);
    a.insert(a.end(), {"--out", folder_path(folder)});
    return a;
}

std::string ZoomSettings::run_folder() const { return folder_path(folder); }

json::object ZoomSettings::to_dict() const { return {{"twin", twin}, {"halo", halo}, {"snapshot", snapshot}, {"refine", refine}, {"folder", folder}, {"redshifts", redshifts}, {"figures", figures}}; }

ZoomSettings ZoomSettings::from_dict(const json::object& d) {
    ZoomSettings z;
    const Reader get{d};
    get("twin", z.twin), get("folder", z.folder), get("redshifts", z.redshifts);
    get("halo", z.halo), get("snapshot", z.snapshot), get("refine", z.refine), get("figures", z.figures);
    return z;
}

std::optional<ZoomSettings> zoom_in(const std::string& folder) {
    const auto o = folder.empty() ? std::nullopt : settings_file(fs::path(folder_path(folder)) / "zoom.json");
    if (!o) return std::nullopt;
    ZoomSettings z;
    z.folder = folder;
    z.refine = int(number_in(*o, "refine", 0));
    z.redshifts = join(numbers_in(*o, "redshifts"), ", ");
    if (const json::value* p = o->if_contains("parent"); p && p->is_object()) z.twin = text_in(p->as_object(), "folder");
    const json::value* t = o->if_contains("target");
    z.halo = t && t->is_object() ? int(number_in(t->as_object(), "halo", 0)) : 0;       // (0: not chosen by its number)
    return z;
}

namespace {
std::string name_of(const std::string& folder) { return fs::path(folder_path(folder)).filename().generic_string(); }
// the zoom that stopped in 'folder' and can go on
bool zoom_goes_on(const std::string& folder) {
    const RunState st = run_state(folder);
    return st.kind == "zoom" && st.what == RunState::stopped && !st.code.empty();
}
}  // namespace

std::string ZoomSettings::summary() const {
    if (figures) return "Figures of " + name_of(folder);
    if (zoom_goes_on(folder)) return name_of(folder) + ", continued";       // (whatever cluster the window has now)
    return "Zoom on cluster " + std::to_string(halo) + " of " + name_of(twin) + ", " + std::to_string(refine) + "\xC3\x97 per axis";
}

std::vector<jobs::Step> ZoomSettings::steps() const {
    const std::string to = run_folder(), lamina = lamina_program();
    const jobs::Step draw{"profile and map",
                          {jobs::analysis_python(), jobs::places().repo + "/python/plot/plot_zoom.py", to, "--map"}, jobs::Env{}, "", figures ? "" : summary()};
    if (figures) return {draw};
    return {jobs::Step{"create the zoom's folder", {"mkdir", "-p", to}, jobs::Env{}, "", ""},
            jobs::Step{summary(), zoom_goes_on(folder) ? std::vector<std::string>{lamina, "zoom", to, "--continue"} : argv(lamina), jobs::Env{}, to + "/zoom.runlog", ""},
            draw};
}

jobs::Problems ZoomSettings::problems() const {
    jobs::Problems out;
    auto error = [&](const std::string& s) { out.emplace_back("error", s); };
    const std::string to = run_folder(), kind = folder_kind(to);
    const bool other = !kind.empty() && kind != "zoom";
    const RunState st = run_state(folder);
    if (figures) {
        if (other || st.what != RunState::finished) error("This folder has no finished zoom to draw");
        return out;
    }
    if (!whole_path(to)) return {{"error", kWholePath + folder}};
    if (st.what == RunState::running) return {{"error", running_words(st)}};
    if (other) error("This folder holds another simulation: choose another folder");
    else if (st.what == RunState::finished) error("This zoom is finished (" + plural(st.there, "snapshot") + "): choose another cluster, refinement or folder");
    else if (zoom_goes_on(folder)) return out;
    else if (st.made_with == "gadget4") error("This folder holds a Gadget-4 zoom: choose another folder");
    else if (st.what == RunState::stopped) error("This folder has snapshots of a zoom that cannot go on: choose another folder");
    const RunState parent = run_state(twin);
    if (twin.empty()) out.emplace_back("hint", "Choose the simulation to zoom in on");
    else if (parent.kind != "twin" || parent.what != RunState::finished)
        error("This simulation is not finished" + (parent.kind == "twin" && parent.wanted ? " (" + std::to_string(parent.there) + " of " + plural(parent.wanted, "snapshot") + ")" : std::string()) +
              ": " + twin);
    else if (halo < 1) out.emplace_back("hint", "Find the clusters, then choose one in the table");
    else if (to.empty()) out.emplace_back("hint", "Choose the folder for the zoom");
    if (!out.empty()) return out;
    try {
        const auto from = settings_file(fs::path(folder_path(twin)) / "twin.json");
        redshift_list(redshift_arg(redshifts), from ? number_in(*from, "zstart", kStart) : 0);
    } catch (const std::invalid_argument& e) {
        error(e.what());
    }
    return out;
}

// ---------------------------------------------------------------- a Quijote box
std::string QuijoteSettings::run_folder() const { return folder_path(data_root) + "/Quijote/" + sim(); }

json::object QuijoteSettings::to_dict() const {
    return {{"sim", sim()}, {"folder", run_folder()}, {"cosmology", cosmology}, {"realization", realization}, {"into", into}, {"data_root", data_root},
            {"delete_source", delete_source}};
}

QuijoteSettings QuijoteSettings::from_dict(const json::object& d) {
    QuijoteSettings q;
    const Reader get{d};
    get("cosmology", q.cosmology), get("realization", q.realization), get("into", q.into), get("data_root", q.data_root);
    get("delete_source", q.delete_source);
    return q;
}

std::string QuijoteSettings::summary() const { return "Set up " + sim(); }

std::vector<jobs::Step> QuijoteSettings::steps() const {
    // every snapshot that has arrived (the ticks say what to download); the names, as the folder may be a link to another disk
    std::vector<std::string> a = {lamina_program(), "quijote", download().into, "--out", folder_path(data_root), "--cosmology", cosmology,
                                  "--realization", realization};
    if (delete_source) a.push_back("--delete-source");
    return {jobs::Step{"create the simulation's folder", {"mkdir", "-p", run_folder()}, jobs::Env{}, "", ""},
            jobs::Step{"set up " + sim(), a, jobs::Env{}, run_folder() + "/quijote.runlog", ""}};
}

jobs::Problems QuijoteSettings::problems() const {
    jobs::Problems out;
    std::error_code ec;
    if (!jobs::root_ok(data_root)) out.emplace_back("hint", "No data folder: choose one in Settings");
    else if (realization.empty()) out.emplace_back("error", "Give the box's number");
    else if (into.empty()) out.emplace_back("hint", "Choose the folder to download into");
    else if (!whole_path(runlog::expand_user(into))) out.emplace_back("error", kWholePath + into);
    else {
        // a snapshot's folder with files in it, or the files themselves
        bool some = false;
        for (const auto& e : fs::directory_iterator(download().into, ec)) {
            const std::string n = e.path().filename().generic_string();
            std::error_code no;
            some = some || n.rfind("snap_", 0) == 0 || (n.rfind("snapdir_", 0) == 0 && !fs::is_empty(e.path(), no) && !no);
        }
        if (!some) out.emplace_back("hint", "No snapshot of this box in " + download().into + " yet");
    }
    return out;
}

}  // namespace lamina::simjobs
