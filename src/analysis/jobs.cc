// The launcher's run jobs (see jobs.h): runspec.py's Grids job and the helpers every run job shares.
#include "jobs.h"
#include "jobs_detail.h"

#include "../posix_compat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>

#include "proc.h"
#include "util.h"
#include "../env_knobs.h"

namespace lamina::jobs {

using runlog::py_space;
using runlog::py_strip;

const std::vector<std::string> kDefaultFields = {"density_a", "velocity_a", "gradient_a", "divergence_a",
                                                 "shear_a", "vorticity_a"};
const std::vector<std::string> kDtfeAllowedFields = {"density_a", "velocity_a", "gradient_a",
                                                     "divergence_a", "shear_a", "vorticity_a"};
const std::vector<std::string> kStackDefaultFields = {"density", "streams", "caustic"};
const std::vector<StackField> kStackFields = {
    {"density", "density \xCF\x81/\xCF\x81\xCC\x84", 4}, {"streams", "stream count", 2},
    {"caustic", "caustics", 1},  {"velocity", "velocity", 12},
    {"dispTrace", "velocity dispersion \xCF\x83", 4},   {"velDiv", "divergence", 4}};

namespace detail {

bool contains(const std::vector<std::string>& v, const std::string& x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

bool is_file(const std::string& p) {
    struct stat st;
#ifdef _WIN32
    // (a program named as on Unix, 'DTFE' or 'lamina', is its .exe there)
    if (!(::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) && ::stat((p + ".exe").c_str(), &st) == 0) return S_ISREG(st.st_mode);
#endif
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
bool is_dir(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}
std::string join(const std::string& a, const std::string& b) { return py_path(a + "/" + b); }
std::string name_of(const std::string& p) {    // pathlib's .name
    const std::string n = py_path(p);
    if (n == "/" || n == ".") return "";
    const auto k = n.rfind('/');
    return k == std::string::npos ? n : n.substr(k + 1);
}
std::string expanded(const std::string& p) { return py_path(runlog::expand_user(py_path(p))); }   // Path(p).expanduser()
std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}
std::string snap3(int64_t n) {
    char b[32];
    std::snprintf(b, sizeof b, "%03lld", static_cast<long long>(n));
    return b;
}
bool truthy(const json::value& v) {
    if (v.is_null()) return false;
    if (v.is_bool()) return v.as_bool();
    if (v.is_int64()) return v.as_int64() != 0;
    if (v.is_uint64()) return v.as_uint64() != 0;
    if (v.is_double()) return v.as_double() != 0;
    if (v.is_string()) return !v.as_string().empty();
    if (v.is_array()) return !v.as_array().empty();
    return !v.as_object().empty();
}
bool is_true(const json::value& v) { return v.is_bool() && v.as_bool(); }
bool is_false(const json::value& v) { return v.is_bool() && !v.as_bool(); }
// Python's == between two saved override values (True == 1, 1 == 1.0)
bool py_equal(const json::value& a, const json::value& b) {
    const bool an = a.is_number() || a.is_bool(), bn = b.is_number() || b.is_bool();
    if (an && bn) return *runlog::py_float(a) == *runlog::py_float(b);
    return a == b;
}
// a sorted-keys copy for json.dumps(..., sort_keys=True)
json::value sorted(const json::value& v) {
    if (v.is_object()) {
        std::vector<std::string> keys;
        for (const auto& kv : v.as_object()) keys.emplace_back(kv.key());
        std::sort(keys.begin(), keys.end());
        json::object o;
        for (const auto& k : keys) o[k] = sorted(v.as_object().at(k));
        return o;
    }
    if (v.is_array()) {
        json::array a;
        for (const auto& x : v.as_array()) a.push_back(sorted(x));
        return a;
    }
    return v;
}
json::array str_array(const std::vector<std::string>& v) {
    json::array a;
    for (const auto& s : v) a.emplace_back(s);
    return a;
}

}  // namespace detail
using namespace detail;

// ------------------------------------------------------------------------------------------------ places, tables
namespace {
Places g_places;
std::once_flag g_places_once;
}  // namespace

const Places& places() {
    std::call_once(g_places_once, [] {
        if (g_places.repo.empty()) {
            const char* r = std::getenv("LAMINA_REPO");
            std::string self = self_exe_path();
            std::string repo = r && *r ? r : self.empty() ? "." : self.substr(0, self.rfind('/'));
            g_places.repo = canonical_path(repo);
        }
    });
    return g_places;
}
void set_places(Places p) {
    std::call_once(g_places_once, [] {});
    g_places = std::move(p);
    g_places.repo = canonical_path(g_places.repo);
}

std::string quality_name(const std::string& q) { return q == "fast" ? "Fast" : "Exact"; }
std::string favor_name(const std::string& f) { return f == "speed" ? "Speed" : "Accuracy"; }

std::string advanced_row(const std::string& key) {
    static const std::map<std::string, std::string> m = {
        {"gpu", "Device"}, {"nsub", "Samples per cell axis"}, {"face_gradient", "Velocity derivatives"},
        {"partition", "Partitions per axis"}, {"max_concurrent", "Concurrent triangulations"},
        {"mem_budget_gb", "Memory budget (GB)"}, {"parallel_triangulation", "Parallel triangulation"},
        {"ordered_merge", "Merge order"}, {"precision", "Precision"}};
    return m.at(key);
}
std::string advanced_name(const std::string& key) {
    static const std::map<std::string, std::string> m = {
        {"gpu", "Device"}, {"nsub", "Samples"}, {"face_gradient", "Velocity derivatives"},
        {"partition", "Partitions"}, {"max_concurrent", "Concurrent triangulations"},
        {"mem_budget_gb", "Memory budget"}, {"parallel_triangulation", "Parallel triangulation"},
        {"ordered_merge", "Merge order"}, {"precision", "Precision"}};
    return m.at(key);
}

// ------------------------------------------------------------------------------------------------ builds, machine
std::string binary_name(const std::string& estimator, const std::string& precision, int dim) {
    return std::string(estimator == "ps" ? "PS-DTFE" : "DTFE") + (dim == 2 ? "-2d" : "") +
           (precision == "double" ? "-double" : "");
}
bool binary_built(const std::string& estimator, const std::string& precision, int dim) {
    return is_file(join(places().repo, binary_name(estimator, precision, dim)));
}
std::string build_hint(const std::string& precision, int dim) {
    return std::string("make DTFE PS-DTFE") + (dim == 2 ? " DIM=2" : "") + (precision == "double" ? " DOUBLE=1" : "");
}
namespace {
std::string objdir(const std::string& estimator, const std::string& precision, int dim = 3) {
    return join(places().repo, std::string(estimator == "ps" ? "o_ps" : "o") + (dim == 2 ? "_2d" : "") +
                                   (precision == "double" ? "_d" : ""));
}
}  // namespace
bool gpu_built(const std::string& estimator, const std::string& precision, int dim) {
    if (dim == 2) return false;
    const std::string d = objdir(estimator, precision);
    return is_dir(d) && !exists(d + "/.gpu_mode_off");
}
std::string gpu_backend(const std::string& estimator, const std::string& precision, int dim) {
    if (dim == 2) return "";
    return exists(objdir(estimator, precision) + "/.gpu_mode_metal") ? "Metal" : "";
}
bool tbb_built(const std::string& precision, int dim) {
    return dim == 3 && exists(objdir("ps", precision) + "/.tbb_1");
}
double machine_ram_gb() {
    const long page = ::sysconf(_SC_PAGESIZE), pages = ::sysconf(_SC_PHYS_PAGES);
    if (page <= 0 || pages <= 0) return 0.0;
    return physical_memory_bytes() / 1e9;   // (or a batch job's or container's smaller limit)
}
bool root_ok(const std::string& data_root) { return !py_strip(data_root).empty() && is_dir(expanded(data_root)); }

std::string sim_dir(const std::string& sim, const std::string& data_root) {
    const std::string root = py_strip(data_root).empty() ? "/nonexistent-data-root" : expanded(data_root);
    const std::string flat = join(root, sim);
    const std::string fam = join(root, sim.substr(0, sim.find('-')));
    if (is_dir(flat)) return flat;
    if (fam != flat && is_dir(fam)) return join(fam, sim);
    return flat;
}

// ------------------------------------------------------------------------------------------------ quality, overrides
QualityMode quality_mode(const std::string& quality) {
    QualityMode m;
    m.deposit = quality == "fast" ? "sampled" : "exact";
    return m;
}

void Env::set(const std::string& k, const std::string& v) {
    for (auto& kv : items_)
        if (kv.first == k) {
            kv.second = v;
            return;
        }
    items_.emplace_back(k, v);
}
void Env::update(const Env& o) {
    for (const auto& [k, v] : o.items_) set(k, v);
}
const std::string* Env::get(const std::string& k) const {
    for (const auto& kv : items_)
        if (kv.first == k) return &kv.second;
    return nullptr;
}
json::object Env::to_json() const {
    json::object o;
    for (const auto& [k, v] : items_) o[k] = v;
    return o;
}

std::vector<std::string> JobSpec::advanced_keys() const {
    std::vector<std::string> out;
    for (const char* k : kAdvancedKeys)
        if (!(own_precision() && std::string(k) == "precision")) out.push_back(k);
    return out;
}
QualityMode JobSpec::mode() const { return apply_advanced(quality_mode(quality), *this); }

std::optional<json::value> advanced_value(const std::string& key, const json::value& v) {
    if (key == "gpu") {
        if (v.is_bool() || (v.is_string() && v.as_string() == kDeviceMixed)) return v;
        return std::nullopt;
    }
    if (key == "face_gradient") return v.is_bool() ? std::optional<json::value>(v) : std::nullopt;
    if (key == "parallel_triangulation") return is_true(v) ? std::optional<json::value>(true) : std::nullopt;
    if (key == "ordered_merge") return is_false(v) ? std::optional<json::value>(false) : std::nullopt;
    if (key == "precision")
        return v.is_string() && v.as_string() == "double" ? std::optional<json::value>("double") : std::nullopt;
    if (v.is_bool() || !(v.is_int64() || v.is_uint64() || v.is_double())) return std::nullopt;
    double lo = 0, hi = 0;
    if (key == "nsub") lo = 1, hi = 6;
    else if (key == "partition") lo = 1, hi = 8;
    else if (key == "max_concurrent") lo = 1, hi = 16;
    else if (key == "mem_budget_gb") lo = 1, hi = 4096;
    else return std::nullopt;
    const double x = *runlog::py_float(v);
    if (!(lo <= x && x <= hi) || x != std::floor(x)) return std::nullopt;
    if (key == "mem_budget_gb") return json::value(x);
    return json::value(int64_t(x));
}

Advanced clean_advanced(const json::value& raw, const std::vector<std::string>& keys) {
    Advanced out;
    if (!raw.is_object()) return out;
    for (const auto& k : keys)
        if (const json::value* v = raw.as_object().if_contains(k))
            if (auto c = advanced_value(k, *v)) out.emplace_back(k, std::move(*c));
    return out;
}
Advanced job_advanced(const JobSpec& s) { return clean_advanced(s.advanced, s.advanced_keys()); }
json::object advanced_object(const Advanced& a) {
    json::object o;
    for (const auto& [k, v] : a) o[k] = v;
    return o;
}
namespace {
const json::value* adv_get(const Advanced& a, const std::string& k) {
    for (const auto& kv : a)
        if (kv.first == k) return &kv.second;
    return nullptr;
}
}  // namespace

std::string job_precision(const JobSpec& s);

std::string refusal(const JobSpec& s, const std::string& key, const json::value& value, const std::string& deposit) {
    static const std::map<std::string, std::string> stack_refused = {
        {"nsub", "a slice stack holds exact cell averages"},
        {"face_gradient", "a slice stack takes the face integrals for its divergence"},
        {"parallel_triangulation", "not a slice-stack setting"},
        {"ordered_merge", "not a slice-stack setting"},
        {"precision", "a slice stack runs the single-precision program"}};
    const std::string est = s.estimator();
    const int dim = s.dim();
    const bool ps = est == "ps";
    if (stack_refused.count(key) && s.output() == "stack") return stack_refused.at(key);
    if (key == "gpu") {
        const auto named = s.extra_device_flags();
        if (is_false(value) && !named.count("--gpu")) return "";
        if (!named.empty()) return "the extra options name the device";
        if (dim == 2) return "the 2D programs run on the CPU";
        if (!job_gpu_built(s)) return "this build has no GPU (METAL=1 on a Mac)";
        if (value.is_string() && value.as_string() == kDeviceMixed) {
            if (!ps) return "standard DTFE runs on one device";
            if (job_precision(s) == "double") return "the double-precision deposit is not shared";
            if (deposit != "exact") return "only the Exact deposit can be shared";
        }
        return "";
    }
    if (key == "nsub") {
        if (!ps) return "standard DTFE samples at the program's own count";
        return deposit == "exact" ? "Exact uses no samples" : "";
    }
    if (key == "face_gradient") {
        if (!ps) return "a PS-DTFE setting";
        if (dim == 2) return "the 2D programs have no face integrals";
        if (const auto r = s.extra_names_route(); r && *r) return "the extra options name the route";
        if (truthy(value) && deposit != "exact") return "the face integrals need Exact";
        if (truthy(value) && s.halo_release() > 0) return "the halo release keeps the stream average";
        return "";
    }
    if (key == "parallel_triangulation") {
        if (!ps) return "a PS-DTFE setting";
        if (dim == 2) return "3D only";
        return tbb_built(job_precision(s), dim) ? "" : "this build has no TBB";
    }
    if (key == "ordered_merge") {
        if (!ps) return "a PS-DTFE setting";
        if (const auto r = s.extra_names_merge(); r && *r) return "the extra options name the merge";
        return "";
    }
    if (key == "precision")
        return binary_built(est, "double", dim) ? ""
                                                : binary_name(est, "double", dim) + " is not built (Setup builds the pair)";
    return "";
}

std::string job_favor(const JobSpec& s) { return one_of(kFavors, s.favor) ? s.favor : kFavorDefault; }

bool favor_applies(const JobSpec& s, std::optional<std::string> deposit) {
    const std::string dep = deposit ? *deposit : quality_mode(s.quality).deposit;
    return s.estimator() == "ps" && s.dim() != 2 && dep == "exact" && job_precision(s) == "single" &&
           gpu_built("ps", "single", 3) && s.extra_device_flags().empty();
}

QualityMode apply_advanced(QualityMode mode, const JobSpec& s) {
    const Advanced adv = job_advanced(s);
    bool gpu_passed = false;
    for (const auto& [k, v] : adv) {
        if (!(k == "gpu" || k == "nsub" || k == "face_gradient" || k == "parallel_triangulation" ||
              k == "ordered_merge"))
            continue;
        if (!refusal(s, k, v, mode.deposit).empty()) continue;
        if (k == "gpu") {
            gpu_passed = true;
            const bool on = !is_false(v);
            mode.gpu = on;
            if (on && mode.deposit == "exact" && s.estimator() == "ps" && s.dim() != 2)
                mode.gpu_share = (v.is_string() && v.as_string() == kDeviceMixed) ? kDeviceMixed : "1";
        } else if (k == "nsub") {
            mode.nsub = *runlog::py_int(v);
        } else if (k == "face_gradient") {
            mode.face_gradient = v.as_bool();
        } else if (k == "parallel_triangulation") {
            mode.parallel_triangulation = v.as_bool();
        } else if (k == "ordered_merge") {
            mode.ordered_merge = v.as_bool();
        }
    }
    if (!gpu_passed && favor_applies(s, mode.deposit)) {
        const std::string f = job_favor(s);
        mode.favor = f;
        if (f == "accuracy") mode.gpu = false;
        else mode.gpu_share = kFavorGpuShare;
    }
    return mode;
}

namespace {
bool share_mixes(const std::string& share) {
    const auto f = runlog::py_float(json::value(share));
    return f && 0.0 < *f && *f < 1.0;
}
// the value of one of the four overrides QualityMode does not hold, where the job passes it
std::optional<json::value> passed(const JobSpec& s, const std::string& key) {
    const Advanced adv = job_advanced(s);
    const json::value* v = adv_get(adv, key);
    if (!v || !refusal(s, key, *v, "").empty()) return std::nullopt;
    return *v;
}
}  // namespace

bool job_mixes(const JobSpec& s, const QualityMode* m_in, const std::string& reported) {
    const QualityMode m = m_in ? *m_in : s.mode();
    const bool on_gpu = m.gpu ? *m.gpu : reported == "gpu";
    if (!(s.estimator() == "ps" && s.dim() != 2 && on_gpu && m.deposit == "exact" && job_precision(s) == "single" &&
          s.extra_device_flags().empty()))
        return false;
    return m.gpu_share == kDeviceMixed || (m.gpu_share == "auto" && s.run_mode == "performance") ||
           share_mixes(m.gpu_share);
}

std::string job_precision(const JobSpec& s) {
    if (const auto own = s.own_precision()) return *own;
    const auto v = passed(s, "precision");
    return v ? std::string(v->as_string()) : "single";
}
bool job_gpu_built(const JobSpec& s) { return gpu_built(s.estimator(), job_precision(s), s.dim()); }
int64_t job_partition(const JobSpec& s) {
    const auto v = passed(s, "partition");
    return v ? *runlog::py_int(*v) : 0;
}
int64_t job_concurrency(const JobSpec& s) {
    const auto v = passed(s, "max_concurrent");
    return v ? *runlog::py_int(*v) : 0;
}
double job_memory_budget(const JobSpec& s) {
    const auto v = passed(s, "mem_budget_gb");
    return v ? *runlog::py_float(*v) : 0.0;
}

std::vector<std::pair<std::string, std::string>> advanced_refused(const JobSpec& s) {
    const Advanced adv = job_advanced(s);
    const std::string deposit = adv.empty() ? "" : s.mode().deposit;
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& [k, v] : adv)
        if (auto why = refusal(s, k, v, deposit); !why.empty()) out.emplace_back(k, why);
    return out;
}

std::string g_text(double v) { return fmt("%g", v); }

std::string advanced_value_text(const std::string& key, const json::value& v) {
    if (key == "gpu") {
        if (v.is_string() && v.as_string() == kDeviceMixed) return "CPU + GPU";
        return is_true(v) ? "GPU" : "CPU";
    }
    if (key == "face_gradient") return truthy(v) ? "Exact face integrals" : "Stream average";
    if (key == "parallel_triangulation") return "On";
    if (key == "ordered_merge") return "Completion order";
    if (key == "precision") return "Double";
    return g_text(*runlog::py_float(v));
}

std::vector<std::pair<json::value, std::string>> advanced_choices(const JobSpec& s, const std::string& key) {
    const std::string est = s.estimator(), prec = job_precision(s);
    const int dim = s.dim();
    const bool gpu = gpu_built(est, prec, dim);
    std::vector<json::value> values;
    if (key == "gpu") {
        values.emplace_back(false);
        if (gpu) values.emplace_back(true);
        if (gpu && est == "ps" && dim != 2 && prec == "single") values.emplace_back(kDeviceMixed);
    } else if (key == "face_gradient") {
        values = {true, false};
    } else if (key == "parallel_triangulation") {
        if (tbb_built(prec, dim)) values.emplace_back(true);
    } else if (key == "ordered_merge") {
        values.emplace_back(false);
    } else if (key == "precision") {
        values.emplace_back("double");
    }
    std::vector<std::pair<json::value, std::string>> out{{nullptr, kAutomatic}};
    for (const auto& v : values) out.emplace_back(v, advanced_value_text(key, v));
    return out;
}

std::vector<std::string> advanced_rows(const JobSpec& s) {
    const std::string est = s.estimator();
    const int dim = s.dim();
    const bool ps = est == "ps", three = dim != 2;
    std::vector<std::string> out;
    for (const char* k0 : kAdvancedKeys) {
        const std::string k = k0;
        bool shown = true;
        if (k == "gpu") shown = three;
        else if (k == "nsub") shown = ps;
        else if (k == "face_gradient") shown = ps && three;
        else if (k == "parallel_triangulation") shown = ps && three;
        else if (k == "ordered_merge") shown = ps;
        else if (k == "precision") shown = !s.own_precision() && binary_built(est, "double", dim);
        if (shown) out.push_back(k);
    }
    return out;
}

namespace {
bool in_range_key(const std::string& k) {
    return k == "nsub" || k == "partition" || k == "max_concurrent" || k == "mem_budget_gb";
}
std::string value_words(const std::string& key, const json::value& v) {
    const std::string text = advanced_value_text(key, v);
    if (key == "mem_budget_gb") return text + " GB";
    if (key == "gpu" || in_range_key(key)) return text;
    std::string low = text;
    for (auto& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
    return low;
}
}  // namespace

std::string advanced_text(const JobSpec& s) {
    std::string out;
    for (const auto& [k, v] : job_advanced(s)) out += (out.empty() ? "" : "; ") + advanced_name(k) + ": " + value_words(k, v);
    return out;
}
std::string advanced_count_text(int64_t n) {
    return std::to_string(n) + " setting" + (n != 1 ? "s" : "") + " in the Advanced group";
}

std::string reported_device(const JobSpec& s, const json::object* checks) {
    if (!checks || checks->empty()) return "";
    const bool built = job_gpu_built(s);
    std::set<std::string> found;
    if (const json::value* recs = checks->if_contains(s.memory_key()); recs && recs->is_object())
        for (const auto& kv : recs->as_object()) {
            if (!kv.value().is_object()) continue;
            const auto& r = kv.value().as_object();
            const json::value* gb = r.if_contains("gpu_built");
            if (!gb || !py_equal(*gb, json::value(built))) continue;
            const json::value* d = r.if_contains("device");
            if (d && d->is_string() && !d->as_string().empty()) found.insert(std::string(d->as_string()));
        }
    return found.size() == 1 ? *found.begin() : "";
}

std::string automatic_text(const JobSpec& s, const std::string& key, const json::object* checks) {
    const std::string est = s.estimator();
    const int dim = s.dim();
    auto other = s.clone();
    json::object rest;
    for (const auto& [k, v] : job_advanced(s))
        if (k != key) rest[k] = v;
    other->advanced = rest;
    const QualityMode m = other->mode();
    const std::string a = std::string(kAutomatic) + ": ";
    if (key == "gpu") {
        if (!job_gpu_built(*other)) return a + "the CPU";
        if (!s.extra_device_flags().empty()) return a + "the extra options name the device";
        std::string rep = reported_device(*other, checks);
        for (auto& c : rep) c = char(std::toupper(static_cast<unsigned char>(c)));
        return a + (rep.empty() ? "the program picks" : "the " + rep);
    }
    if (key == "nsub") {
        if (m.deposit == "exact") return "Exact uses no samples";
        return est == "ps" ? a + std::to_string(m.nsub) : a + "the program's own count";
    }
    if (key == "face_gradient")
        return a + (face_gradient_env(*other) == "1" ? "exact face integrals" : "the stream average");
    if (key == "parallel_triangulation" && est == "ps" && dim != 2 && !tbb_built(job_precision(*other), dim))
        return a + "the sequential insert (this build has no TBB)";
    static const std::map<std::string, std::string> words = {
        {"partition", "the program plans them"},  {"max_concurrent", "the program plans them"},
        {"mem_budget_gb", "the free memory"},     {"parallel_triangulation", "the program's own rule"},
        {"ordered_merge", "index order"},         {"precision", "single"}};
    return a + words.at(key);
}

void keep_run_count(JobSpec& s, const runlog::RunRecord& rec) {
    const auto n = rec.nsub();
    if (rec.estimator() != "ps" || rec.exact() || !n || !*n || !(1 <= *n && *n <= 6) || s.estimator() != "ps" ||
        adv_get(job_advanced(s), "nsub"))
        return;
    const QualityMode m = s.mode();
    if (m.deposit == "sampled" && m.nsub != *n) {
        json::object o = s.advanced.is_object() ? s.advanced.as_object() : json::object();
        o["nsub"] = *n;
        s.advanced = o;
    }
}

Problems advanced_problems(const JobSpec& s) {
    const Advanced adv = job_advanced(s);
    if (adv.empty()) return {};
    Problems out{{"info", "Advanced: " + advanced_text(s)}};
    const auto refused = advanced_refused(s);
    bool pt_refused = false;
    for (const auto& [k, why] : refused) {
        out.emplace_back("warning", "Advanced: " + advanced_name(k) + " set to " + value_words(k, *adv_get(adv, k)) +
                                        " is not passed: " + why + "; Automatic applies");
        if (k == "parallel_triangulation") pt_refused = true;
    }
    if (adv_get(adv, "parallel_triangulation") && !pt_refused)
        out.emplace_back("warning", "parallel triangulation: two identical runs still write the same single-precision "
                                    "grids to the byte, but a double-precision job and the point values differ at "
                                    "rounding (the stream counts do not)");
    const double budget = job_memory_budget(s), ram = machine_ram_gb();
    if (budget != 0 && ram != 0 && budget > ram)
        out.emplace_back("warning", "memory budget " + g_text(budget) + " GB is more than this machine's " +
                                        fmt("%.0f", ram) + " GB: the run may swap");
    return out;
}

namespace {
const char* const kRunsOnMixedTip =
    "A run split into partitions deposits some of them on the CPU and the others on the GPU;\n"
    "a small or unsplit run deposits on the GPU alone. The program's log says which.";
}

std::string runs_on_text(const JobSpec& s, const json::object* checks) {
    if (s.dim() == 2) return "Runs on: the CPU (the 2D programs have no GPU)";
    if (!job_gpu_built(s)) return "Runs on: the CPU (this build has no GPU)";
    const QualityMode m = s.mode();
    if (m.favor == "accuracy") return "Runs on: the CPU (Accuracy)";
    if (m.gpu) {
        const std::string device = !*m.gpu ? "CPU" : job_mixes(s, &m) ? "CPU and the GPU together" : "GPU";
        return "Runs on: the " + device + " (set in Advanced)";
    }
    const auto named = s.extra_device_flags();
    const std::string reported = reported_device(s, checks);
    if (m.favor == "speed" && reported != "cpu") return "Runs on: the CPU and the GPU together (Speed)";
    const std::string share = named.count("--gpu-share") ? ", with their GPU share" : "";
    if (reported == "gpu") return "Runs on: the GPU (as the memory check reported" + share + ")";
    if (!reported.empty()) return "Runs on: the CPU (as the memory check reported)";
    if (named.count("--gpu")) return "Runs on: the GPU (set in the Extra options" + share + ")";
    return "Runs on: the device the program picks ('Check memory' names it)";
}

std::string runs_on_tip(const JobSpec& s, const json::object* checks) {
    if (!job_gpu_built(s)) return "";
    const std::string reported = reported_device(s, checks);
    if (s.mode().favor == "speed" && reported != "cpu") return kRunsOnMixedTip;
    return job_mixes(s, nullptr, reported) ? kRunsOnMixedTip : "";
}

// ------------------------------------------------------------------------------------------------ routes and checks
bool face_gradient_applies(const JobSpec& s) {
    const QualityMode m = s.mode();
    return m.deposit == "exact" && !(s.halo_release() > 0) && s.dim() == 3;
}
std::string face_gradient_env(const JobSpec& s) {
    if (!s.mode().face_gradient) return "0";
    return face_gradient_applies(s) ? "1" : "";
}
bool face_route_on(const JobSpec& s) { return s.estimator() == "ps" && face_gradient_env(s) == "1"; }

namespace {
bool from_gradient(const std::string& f) {
    return f == "gradient_a" || f == "divergence_a" || f == "shear_a" || f == "vorticity_a";
}
}  // namespace

Problems quality_problems(const JobSpec& s, bool derivatives) {
    const QualityMode m = s.mode();
    Problems out;
    const bool any = std::any_of(s.fields.begin(), s.fields.end(), from_gradient);
    if (derivatives && any && !face_gradient_applies(s)) {
        if (m.deposit != "exact")
            out.emplace_back("info", "Fast: PS-DTFE's velocity derivatives are the stream average");
        else if (m.face_gradient)
            out.emplace_back("info", "Exact with halo release, or in 2D: the velocity derivatives are the stream "
                                     "average; no mass-flux divergence");
    }
    if (m.deposit != "exact" && s.caustics)
        out.emplace_back("info", "Fast with caustics: the classes are recorded per sample point; some fold cells "
                                 "show none");
    return out;
}

Problems ps_option_problems(const JobSpec& s) {
    const QualityMode m = s.mode();
    Problems out;
    if (s.fields.empty()) out.emplace_back("error", "no fields selected");
    if (s.caustic_cusps && !s.caustics) out.emplace_back("error", "caustic cusps need 'caustics' switched on");
    if (s.caustic_cusps && m.gpu && *m.gpu)
        out.emplace_back("warning", "caustic cusps are a CPU-deposit pass; the GPU run leaves them to the CPU");
    const auto q = quality_problems(s);
    out.insert(out.end(), q.begin(), q.end());
    return out;
}

Problems run_option_problems(const JobSpec& s) {
    Problems out;
    if (!one_of(kQualities, s.quality)) out.emplace_back("error", "Quality: unknown value " + s.quality + " (exact or fast)");
    if (!one_of(kRunModes, s.run_mode)) out.emplace_back("error", "Machine use: unknown value " + s.run_mode);
    if (const char* omp = std::getenv("OMP_NUM_THREADS"); omp && *omp)
        out.emplace_back("info", std::string("OMP_NUM_THREADS=") + omp +
                                     " in the launcher's environment keeps the thread count whatever the machine use");
    if (!s.tess_cache.empty()) {
        const std::string d = expanded(s.tess_cache);
        if (canonical_path(d).find("Mobile Documents") != std::string::npos)
            out.emplace_back("error", "the tessellation cache is on iCloud Drive; the binary refuses it (use a local "
                                      "folder, e.g. ~/Library/Caches/lamina/tessellations)");
        else if (!is_dir(d) && s.is_custom())
            out.emplace_back("error", "tessellation cache folder does not exist: " + d);
    }
    return out;
}

Env run_option_env(const JobSpec& s) {
    Env env;
    const double budget = job_memory_budget(s);
    if (budget > 0) env.set("LAMINA_MEM_BUDGET_GB", g_text(budget));
    if (!s.tess_cache.empty()) env.set("TESSELLATION_CACHE", expanded(s.tess_cache));
    if (!s.keep_tess && !s.is_custom()) env.set("KEEP_TESSELLATION", "0");     // (on: the drivers' default)
    if (!s.brick_grids && !s.is_custom()) env.set("BRICK_GRIDS", "0");         // (on: the drivers' default)
    if (!s.mean_field_grids && !s.is_custom()) env.set("MEAN_FIELD_GRIDS", "0"); // (on: the drivers' default)
    if (!s.mean_field_extra.empty() && !s.is_custom()) env.set("MEAN_FIELD_EXTRA", s.mean_field_extra);
    if (!s.stream_twins.empty() && !s.is_custom() && s.estimator() == "ps") env.set("PS_STREAM_TWINS", s.stream_twins);
    if (!s.density_weighted.empty() && !s.is_custom() && s.estimator() == "ps")
        env.set("PS_DENSITY_WEIGHTED", s.density_weighted);
    return env;
}

Env gpu_pin_env(std::optional<bool> gpu) {
    Env e;
    e.set("LAMINA_GPU", !gpu ? "auto" : *gpu ? "1" : "0");
    return e;
}

Env ps_run_env(const JobSpec& s) {
    const QualityMode m = s.mode();
    Env e = gpu_pin_env(m.gpu);
    e.set("PARALLEL_TRIANGULATION", m.parallel_triangulation ? "1" : "0");
    e.set("PS_MERGE", m.ordered_merge ? "index-order" : "completion-order");
    e.set("LAMINA_RESUME", s.start_over ? "0" : "1");
    if (s.start_over) e.set("FORCE", "1");      // (and a snapshot already made with these settings is run again)
    e.set("LAMINA_RUN_MODE", s.run_mode);
    e.set("GPU_SHARE", m.gpu_share);
    return e;
}

Env ps_exact_env(bool exact) {
    Env e;
    e.set("LAMINA_EXACT_AVERAGE", exact ? "1" : "0");
    return e;
}

Problems root_problems(const std::string& data_root) {
    if (py_strip(data_root).empty())
        return {{"error", "no data root: choose the folder that holds the simulations (the Data root field, or Setup)"}};
    const std::string root = expanded(data_root);
    if (is_dir(root)) return {};
    return {{"error", "data root not found: " + root + " (an external disk that is unplugged?)"}};
}

namespace {
std::string gb_text(const std::optional<double>& gb) { return gb ? fmt(", %.1f GB", *gb) : ""; }
}  // namespace

Problems busy_problems() {
    const auto procs = machine::dtfe_processes();
    Problems out;
    auto list = [](const std::vector<machine::Process>& v) {
        std::string s;
        for (size_t k = 0; k < v.size(); k++)
            s += (k ? ", " : "") + v[k].name + " (pid " + std::to_string(v[k].pid) + gb_text(v[k].gb) + ")";
        return s;
    };
    if (!procs.runs.empty())
        out.emplace_back("warning", "already running: " + list(procs.runs) +
                                        "; two production runs do not fit in memory together");
    if (!procs.servers.empty())
        out.emplace_back("info", "a tessellation loaded in Explore: " + list(procs.servers) +
                                     "; a large run has to fit beside it (Unload it on Explore's Zoom tab if it does not)");
    return out;
}

Problems scratch_problems(const std::string& scratch_dir) {
    if (scratch_dir.empty()) return {};
    const std::string sd = expanded(scratch_dir);
    if (!is_dir(sd)) return {{"error", "scratch directory does not exist: " + sd}};
    if (canonical_path(sd).find("Mobile Documents") != std::string::npos)
        return {{"error", "the scratch directory is on iCloud Drive; the binary refuses it "
                          "(use a local path, e.g. /private/tmp/dtfe-scratch)"}};
    return {};
}

Problems precision_problems(const std::string& estimator, const std::string& precision, int dim) {
    if (precision != "single" && precision != "double")
        return {{"error", "unknown precision '" + precision + "' (single or double)"}};
    if (precision == "double" && !binary_built(estimator, "double", dim)) {
        const std::string gpu = dim == 2 ? "" : ", with METAL=1 on Apple Silicon";
        return {{"error", "the double-precision program " + binary_name(estimator, "double", dim) + " is not built: " +
                              (dim == 3 ? "Setup builds the pair (or " : "build it with ") + "'" +
                              build_hint("double", dim) + "'" + gpu + (dim == 3 ? ")" : "")}};
    }
    return {};
}

std::vector<std::string> dtfe_fields(const std::vector<std::string>& fields) {
    std::vector<std::string> out;
    for (const auto& f : kDtfeAllowedFields)
        if (contains(fields, f)) out.push_back(f);
    return out;
}

double grids_gb(int64_t grid, const std::vector<std::string>& fields, const std::string& precision, int dim, bool face,
                const std::string& twins, const std::string& density_weighted) {
    static const std::map<std::string, int> bytes = {{"density_a", 4}, {"velocity_a", 12}, {"gradient_a", 0},
                                                     {"divergence_a", 4}, {"shear_a", 20}, {"vorticity_a", 12},
                                                     {"dispersion_a", 24}};
    auto post = [](const std::string& f) { return f == "divergence_a" || f == "shear_a" || f == "vorticity_a"; };
    // the stream-average twins the face gradient keeps (PS_STREAM_TWINS; none: no stream average deposited either)
    std::string spaced = " " + twins + " ";
    std::replace(spaced.begin(), spaced.end(), ',', ' ');
    const bool all = spaced.find(" all ") != std::string::npos;
    const bool none = !all && (spaced.find_first_not_of(' ') == std::string::npos || spaced.find(" none ") != std::string::npos);
    auto wants = [&](const char* w) { return all || spaced.find(std::string(" ") + w + " ") != std::string::npos; };
    auto twin = [&](const std::string& f) {
        return f == "gradient_a" && wants("gradient") ? 36 : f == "shear_a" && wants("shear") ? 20
               : f == "vorticity_a" && wants("vorticity") ? 12 : 0;
    };
    int64_t b = 8;
    for (const auto& f : fields)
        if (!post(f)) b += bytes.count(f) ? bytes.at(f) : 12;
    int64_t before = 0, after = 0;
    for (const auto& f : fields)
        if (post(f)) after += bytes.at(f);
    if (std::any_of(fields.begin(), fields.end(), from_gradient)) {
        const bool face3 = face && dim == 3;
        b += 36;   // (the gradient grid the derivatives are made from: the mean flow's under the face gradient)
        if (face3) {
            int64_t kept = 4 + (wants("divergence") && !none ? 4 : 0);   // the mass flux divergence, the divergence's twin
            for (const auto& f : fields) kept += twin(f);
            before = 15 * 4 + kept + (contains(fields, "velocity_a") ? 0 : 12);
            after += kept;
        }
    }
    // the density-weighted fields (PS_DENSITY_WEIGHTED, 3D): their grids, and while the deposit runs the face sums of
    // the momentum and the density the derivatives are made from (3 + 1 per face, the faces once: 16 B as Real)
    if (dim == 3) {
        std::string dw = " " + density_weighted + " ";
        std::replace(dw.begin(), dw.end(), ',', ' ');
        const bool dw_all = dw.find(" all ") != std::string::npos;
        auto dw_wants = [&](const char* w) { return dw_all || dw.find(std::string(" ") + w + " ") != std::string::npos; };
        if (dw_wants("velocity")) b += 12;
        const int64_t derivs = (dw_wants("divergence") ? 4 : 0) + (dw_wants("shear") ? 20 : 0) +
                               (dw_wants("vorticity") ? 12 : 0);
        if (derivs > 0) {
            before += 3 * 16;
            after += derivs;
        }
    }
    b += std::max(before, after);
    if (precision == "double") b *= 2;
    return std::pow(double(grid), dim) * double(b) / 1e9;
}

std::string num(double v) { return v == std::floor(v) && std::isfinite(v) ? std::to_string(int64_t(v)) : py_float_repr(v); }

std::string size_gb(double b) {
    const double gb = b / 1e9;
    if (gb >= 10) {
        std::string digits = fmt("%.0f", gb), out;
        const size_t n = digits.size();
        for (size_t k = 0; k < n; k++) {
            out += digits[k];
            if (k + 1 < n && (n - 1 - k) % 3 == 0) out += ',';
        }
        return out + " GB";
    }
    return gb >= 0.05 ? fmt("%.1f GB", gb) : "< 0.1 GB";
}

std::string snaps_text(const std::vector<int64_t>& snaps_in) {
    std::set<int64_t> u(snaps_in.begin(), snaps_in.end());
    std::vector<int64_t> s(u.begin(), u.end());
    std::string out;
    for (size_t k = 0; k < s.size() && k < 8; k++) out += (k ? " " : "") + snap3(s[k]);
    if (s.size() > 8) out += " (+" + std::to_string(s.size() - 8) + ")";
    return out;
}

// ------------------------------------------------------------------------------------------------ commands as text
std::string q(const std::string& s) {
    bool plain = !s.empty();
    for (char c : s)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '/' || c == ':' || c == '=' ||
              c == '+' || c == ',' || c == '-') ||
            static_cast<unsigned char>(c) >= 0x80)
            plain = false;
    if (plain) return s;
    std::string out = "'";
    for (char c : s) out += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return out + "'";
}

std::string display_path(const std::string& a) {
    const std::string py = places().python;
    if (!py.empty() && a == py && which("python3") == a) return "python3";
    if (!lamina_is_abs(a)) return a;
    const std::string p = py_path(a), repo = py_path(places().repo);
    std::string rel;
    if (p == repo) rel = ".";
    else if (repo == "/" ) rel = p.substr(1);
    else if (p.compare(0, repo.size() + 1, repo + "/") == 0) rel = p.substr(repo.size() + 1);
    else return a;
    return rel.find('/') != std::string::npos ? rel : "./" + rel;
}

std::string shell(const std::vector<std::string>& argv, const Env& env) {
    std::string out;
    for (const auto& [k, v] : env.items()) out += (out.empty() ? "" : " ") + k + "=" + q(v);
    for (size_t i = 0; i < argv.size(); i++) out += (out.empty() ? "" : " ") + q(display_path(argv[i]));
    return out;
}

std::string Step::line() const { return shell(argv, env) + (tee.empty() ? "" : " 2>&1 | tee " + q(tee)); }

json::object Step::to_json() const {
    return {{"label", label}, {"argv", str_array(argv)}, {"env", env.to_json()}, {"tee", tee}, {"after", after},
            {"line", line()}};
}

std::string script_text(const std::vector<Step>& steps) {
    std::string out;
    for (size_t k = 0; k < steps.size(); k++) out += (k ? "\n" : "") + steps[k].line();
    return out;
}

namespace {
Step cluster_step(const Step& st) {
    Step c = st;
    if (c.env.has("LAMINA_RUN_MODE")) c.env.set("LAMINA_RUN_MODE", "performance");
    for (size_t i = 0; i + 1 < c.argv.size(); i++)
        if (c.argv[i] == "--run-mode") c.argv[i + 1] = "performance";
    return c;
}
std::string export_line(const Step& st) {
    if (st.tee.empty()) return st.line() + " || failed=$((failed + 1))";
    const std::string log = q(st.tee), part = q(st.tee + ".partial"), failed = q(st.tee + ".failed");
    return "if " + shell(st.argv, st.env) + " 2>&1 | tee " + part + "; then\n    mv -f " + part + " " + log +
           " && rm -f " + failed + "\nelse\n    mv -f " + part + " " + failed + "; failed=$((failed + 1))\nfi";
}
}  // namespace

std::string export_script(const std::vector<Step>& steps_in, const std::string& title, const json::object* slurm,
                          const std::string& now_text) {
    std::vector<Step> steps = steps_in;
    if (slurm)
        for (auto& st : steps) st = cluster_step(st);
    // (the AppImage's own folder is gone once the app closes: another Lamina folder, and the machine's Python for the image's)
    const bool image = in_appimage();
    const std::string elsewhere = "REPO=${LAMINA_REPO:?set LAMINA_REPO to a Lamina folder outside the AppImage}";
    if (image)
        for (auto& st : steps) {
            auto inside = [](const std::string& p) { return p.rfind(places().repo + "/python-runtime/", 0) == 0; };
            if (!st.argv.empty() && inside(st.argv[0])) st.argv[0] = "python3";
            if (const std::string* py = st.env.get("PYTHON"); py && inside(*py)) st.env.set("PYTHON", "python3");
        }
    std::vector<std::string> lines{"#!/usr/bin/env bash"};
    if (slurm) {
        auto get = [&](const char* k) -> std::string {
            const json::value* v = slurm->if_contains(k);
            if (!v || v->is_null()) return "";
            if (v->is_string()) return std::string(v->as_string());
            if ((v->is_int64() && v->as_int64() == 0) || (v->is_double() && v->as_double() == 0)) return "";
            return machine::py_str(*v);
        };
        std::vector<std::pair<std::string, std::string>> opts = {
            {"job-name", get("job_name").empty() ? "dtfe" : get("job_name")}, {"time", get("time")},
            {"cpus-per-task", get("cpus")}, {"mem", get("mem")}, {"partition", get("partition")},
            {"output", "%x-%j.log"}};
        if (!get("mail").empty()) {
            opts.emplace_back("mail-type", "END,FAIL");
            opts.emplace_back("mail-user", get("mail"));
        }
        for (const auto& [k, v] : opts)
            if (!v.empty()) lines.push_back("#SBATCH --" + k + "=" + v);
    }
    lines.push_back("# " + title);
    lines.push_back("# exported by Lamina on " + now_text + ": " + std::to_string(steps.size()) + " command" +
                    (steps.size() != 1 ? "s" : "") + ", run in order from the repository root");
    if (slurm) {
        // on the cluster: its own checkout (LAMINA_REPO), its modules (scripts/cluster/env.sh), and the job's own CPUs
        // and memory, which the programs read from Slurm and the job's cgroup themselves (no OMP_NUM_THREADS)
        lines.push_back("# (on the cluster: set LAMINA_REPO to Lamina's folder there, or fix REPO, and fix the data paths;");
        lines.push_back("# docs/cluster.md)");
        lines.push_back(image ? elsewhere : "REPO=${LAMINA_REPO:-" + q(places().repo) + "}");
        lines.push_back("cd \"$REPO\" || exit 1");
        lines.push_back("# the cluster's compilers and libraries, as the build had them (EESSI, or LAMINA_MODULES)");
        lines.push_back("if type module >/dev/null 2>&1 && [ -f scripts/cluster/env.sh ]; then . scripts/cluster/env.sh || exit 1; fi");
        lines.push_back("./lamina resources   # the CPUs, memory and time this job gives: the programs take them themselves");
        lines.push_back("# machine use: performance on the cluster (the launcher's choice is for this machine)");
    } else {
        lines.push_back(image ? "# (on another machine: fix the data paths first)" : "# (on another machine: fix REPO and the data paths first)");
        lines.push_back(image ? elsewhere : "REPO=" + q(places().repo));
        lines.push_back("cd \"$REPO\" || exit 1");
    }
    lines.push_back("set -o pipefail");
    lines.push_back("failed=0");
    for (const auto& st : steps) {
        lines.push_back("# " + st.label);
        lines.push_back(export_line(st));
    }
    lines.push_back("[ \"$failed\" -eq 0 ] || echo \"$failed step(s) failed\" >&2");
    lines.push_back("exit \"$failed\"");
    lines.push_back("");
    std::string out;
    for (size_t k = 0; k < lines.size(); k++) out += (k ? "\n" : "") + lines[k];
    return out;
}

// ------------------------------------------------------------------------------------------------ memory checks
std::string strip_ansi(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
            size_t j = i + 2;
            while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == ';')) j++;
            if (j < s.size() && std::isalpha(static_cast<unsigned char>(s[j])) &&
                static_cast<unsigned char>(s[j]) < 0x80) {
                i = j + 1;
                continue;
            }
        }
        out += s[i++];
    }
    return out;
}

namespace {
// str.splitlines(keepends=True) in UTF-8 text: the lines with their ends
std::vector<std::string> splitlines_keep(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0, i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t end = 0;
        if (c == '\r') end = (i + 1 < n && s[i + 1] == '\n') ? i + 2 : i + 1;
        else if (c == '\n' || c == '\v' || c == '\f' || c == 0x1c || c == 0x1d || c == 0x1e) end = i + 1;
        else if (c == 0xC2 && i + 1 < n && static_cast<unsigned char>(s[i + 1]) == 0x85) end = i + 2;
        else if (c == 0xE2 && i + 2 < n && static_cast<unsigned char>(s[i + 1]) == 0x80 &&
                 (static_cast<unsigned char>(s[i + 2]) == 0xA8 || static_cast<unsigned char>(s[i + 2]) == 0xA9))
            end = i + 3;
        if (end) {
            out.push_back(s.substr(start, end - start));
            start = i = end;
        } else {
            i++;
        }
    }
    if (start < n) out.push_back(s.substr(start));
    return out;
}
bool word_char(char c) {
    const auto u = static_cast<unsigned char>(c);
    return u >= 0x80 || std::isalnum(u) || c == '_';
}
// \w+= at i
bool word_eq_at(const std::string& s, size_t i) {
    size_t j = i;
    while (j < s.size() && word_char(s[j])) j++;
    return j > i && j < s.size() && s[j] == '=';
}
}  // namespace

std::vector<std::pair<int64_t, json::object>> parse_reports(const std::string& text_in) {
    const std::string text = strip_ansi(text_in);
    std::vector<std::pair<int64_t, json::object>> out;
    auto put = [&](int64_t k, json::object rec) {
        for (auto& kv : out)
            if (kv.first == k) {
                kv.second = std::move(rec);
                return;
            }
        out.emplace_back(k, std::move(rec));
    };
    size_t run_start = 0, pos = 0;
    for (const auto& line_k : splitlines_keep(text)) {
        const size_t start = pos;
        pos += line_k.size();
        if (line_k.compare(0, 9, "RUNNING: ") == 0) {
            run_start = start;
            continue;
        }
        std::string line = line_k;
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        // AUTO-TUNE-REPORT (?:snap=(\d+) )?(\w+=.*)$  (search; '.' stops at a line end inside the line)
        std::optional<int64_t> snap;
        std::optional<std::string> body;
        const std::string head = "AUTO-TUNE-REPORT ";
        for (size_t k = line.find(head); k != std::string::npos && !body; k = line.find(head, k + 1)) {
            const size_t p = k + head.size();
            std::string rest = line.substr(p);
            if (rest.find('\n') != std::string::npos) continue;
            if (rest.compare(0, 5, "snap=") == 0) {
                size_t j = 5;
                while (j < rest.size() && std::isdigit(static_cast<unsigned char>(rest[j]))) j++;
                if (j > 5 && j < rest.size() && rest[j] == ' ' && word_eq_at(rest, j + 1)) {
                    snap = std::stoll(rest.substr(5, j - 5));
                    body = rest.substr(j + 1);
                    break;
                }
            }
            if (word_eq_at(rest, 0)) body = rest;
        }
        if (!body) continue;
        json::object rec;
        for (const auto& kv : runlog::py_split(*body)) {
            const auto eq = kv.find('=');
            const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
            if (k == "partition" || k == "mc" || k == "over_budget") {
                if (const auto i = runlog::py_int_text(v)) rec[k] = *i;
            } else if (const auto f = runlog::py_float(json::value(v))) {
                rec[k] = *f;
            }
        }
        const std::string device = runlog::read_device(text, run_start, start);
        if (!device.empty()) rec["device"] = device;
        put(snap ? *snap : 0, std::move(rec));
    }
    return out;
}

std::string report_split_text(const json::object& rec, const std::string& estimator, int dim) {
    auto geti = [&](const char* k) -> int64_t {
        const json::value* v = rec.if_contains(k);
        const auto i = v ? runlog::py_int(*v) : std::nullopt;
        return i ? *i : 1;
    };
    const int64_t p = geti("partition"), mc = geti("mc");
    const std::string power = dim == 2 ? kSquare : kCube;
    if (estimator == "ps")
        return p > 1 ? std::to_string(p) + power + " partitions, " + std::to_string(mc) + " at a time" : "one tessellation";
    const std::string threads = std::to_string(mc) + " thread" + (mc != 1 ? "s" : "");
    return p > 1 ? std::to_string(p) + power + " partitions one after another, " + threads + " each"
                 : "one domain, " + threads;
}

// ------------------------------------------------------------------------------------------------ slice stacks
std::optional<StackState> stack_state(const std::string& path) {
    const std::string side = join(path, "stack.json");
    if (!is_file(side)) return std::nullopt;
    StackState st;
    try {
        std::ifstream f(side, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        boost::system::error_code ec;
        const json::value d = parse_json(ss.str(), ec);
        // the reason in words, without the parser's source location (Python's json says it its own way: the
        // tests leave the words in brackets out)
        if (ec) throw std::runtime_error("not JSON: " + ec.message());
        if (!d.is_object()) throw std::runtime_error("'" + std::string(d.is_array() ? "list" : "value") +
                                                     "' object has no attribute 'get'");
        const auto& o = d.as_object();
        const json::value* m = o.if_contains("method");
        st.method = m ? machine::py_str(*m) : "point";
        if (const json::value* fs = o.if_contains("fields")) {
            if (!fs->is_array()) throw std::runtime_error("fields is not a list");
            for (const auto& x : fs->as_array()) st.fields.push_back(machine::py_str(x));
        }
        auto geti = [&](const char* k) {
            const json::value* v = o.if_contains(k);
            if (!v) return int64_t(0);
            const auto i = runlog::py_int(*v);
            if (!i) throw std::runtime_error(std::string("invalid ") + k);
            return *i;
        };
        st.slices = geti("slices");
        st.nu = geti("nu");
        st.nv = geti("nv");
        const std::string done = join(path, "done.u8");
        if (is_file(done)) {
            std::ifstream g(done, std::ios::binary);
            char b[65536];
            while (g) {
                g.read(b, sizeof b);
                for (std::streamsize k = 0; k < g.gcount(); k++) st.written += b[k] != 0;
            }
        }
        return st;
    } catch (const std::exception& e) {
        StackState bad;
        bad.error = e.what();
        return bad;
    }
}

bool stack_process(const std::string& args) {
    auto lower = [](std::string s) {
        for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    const std::string s = lower(args);
    const size_t nl = s.find('\n');
    const std::string line = nl == std::string::npos ? s : s.substr(0, nl);   // '.' stops at a line end
    // ^.*?(?:^|/)lamina\s+stack(?:\s|$)
    for (size_t k = line.find("lamina"); k != std::string::npos; k = line.find("lamina", k + 1)) {
        if (k != 0 && line[k - 1] != '/') continue;
        size_t j = k + 6;
        const size_t ws = j;
        while (j < s.size() && py_space(s[j])) j++;
        if (j == ws || s.compare(j, 5, "stack") != 0) continue;
        const size_t e = j + 5;
        if (e == s.size() || py_space(s[e])) return true;
    }
    // ^\S*python[\d.]*\s+(?:-\S+\s+)*.*?pointeval_stack\.py(?:\s|$)
    size_t t = 0;
    while (t < s.size() && !py_space(s[t])) t++;
    const std::string first = s.substr(0, t);
    bool py = false;
    for (size_t k = first.find("python"); k != std::string::npos; k = first.find("python", k + 1)) {
        size_t j = k + 6;
        while (j < first.size() && (std::isdigit(static_cast<unsigned char>(first[j])) || first[j] == '.')) j++;
        if (j == first.size()) py = true;
    }
    if (!py || t == s.size()) return false;
    size_t r = t;
    while (r < s.size() && py_space(s[r])) r++;
    const size_t rest_end = s.find('\n', r);
    const std::string rest = s.substr(r, rest_end == std::string::npos ? std::string::npos : rest_end - r);
    const std::string word = "pointeval_stack.py";
    for (size_t k = rest.find(word); k != std::string::npos; k = rest.find(word, k + 1)) {
        const size_t e = r + k + word.size();
        if (e == s.size() || py_space(s[e])) return true;
    }
    return false;
}

namespace {
std::mutex& g_stack_mutex = *new std::mutex;   // (never destroyed: a background check may still use it at exit)
double g_stack_time = -1e9;
std::vector<std::pair<int64_t, std::string>>& g_stack_runs = *new std::vector<std::pair<int64_t, std::string>>;
}  // namespace

std::vector<std::pair<int64_t, std::string>> stack_writers(double max_age) {
    std::lock_guard<std::mutex> lock(g_stack_mutex);
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now - g_stack_time > max_age) {
        const auto r = runlog::capture({"ps", "-axww", "-o", "pid=,ppid=,args="}, 5.0);
        const std::string text = r ? runlog::utf8_replace(r->second) : "";
        const int64_t me = ::getpid();
        g_stack_runs.clear();
        for (const auto& line : runlog::py_splitlines(text)) {
            // split(None, 2)
            size_t i = 0;
            std::vector<std::string> parts;
            while (parts.size() < 2) {
                while (i < line.size() && py_space(line[i])) i++;
                size_t j = i;
                while (j < line.size() && !py_space(line[j])) j++;
                if (j == i) break;
                parts.push_back(line.substr(i, j - i));
                i = j;
            }
            while (i < line.size() && py_space(line[i])) i++;
            if (parts.size() < 2 || i >= line.size()) continue;
            const std::string args = line.substr(i);
            auto digits = [](const std::string& x) {
                return !x.empty() && std::all_of(x.begin(), x.end(), [](char c) { return c >= '0' && c <= '9'; });
            };
            if (digits(parts[0]) && digits(parts[1]) && std::stoll(parts[1]) != me && stack_process(args))
                g_stack_runs.emplace_back(std::stoll(parts[0]), args);
        }
        g_stack_time = now;
    }
    return g_stack_runs;
}

namespace {
// (?:^|\s)FLAG(?:\s+|=)VALUE(?:\s|$), VALUE matched by 'value_ok' on the text from its start
template <class F>
bool flag_word(const std::string& s, const std::string& flag, F value_len) {
    for (size_t k = s.find(flag); k != std::string::npos; k = s.find(flag, k + 1)) {
        if (k != 0 && !py_space(s[k - 1])) continue;
        size_t j = k + flag.size();
        std::vector<size_t> starts;
        if (j < s.size() && s[j] == '=') starts.push_back(j + 1);
        size_t w = j;
        while (w < s.size() && py_space(s[w])) w++;
        for (size_t x = w; x > j; x--) starts.push_back(x);
        for (const size_t v : starts)
            for (const size_t len : value_len(s, v)) {
                const size_t e = v + len;
                if (e == s.size() || py_space(s[e])) return true;
            }
    }
    return false;
}
std::vector<size_t> literal(const std::string& s, size_t v, const std::string& lit) {
    return s.compare(v, lit.size(), lit) == 0 ? std::vector<size_t>{lit.size()} : std::vector<size_t>{};
}
bool option_given(const std::string& s, const std::string& opt) {    // OPT(?:\s|=) anywhere
    for (size_t k = s.find(opt); k != std::string::npos; k = s.find(opt, k + 1)) {
        const size_t e = k + opt.size();
        if (e < s.size() && (py_space(s[e]) || s[e] == '=')) return true;
    }
    return false;
}
}  // namespace

bool writes_stack(const std::string& args, const std::string& sim, int64_t snap, int64_t grid, const std::string& folder,
                  const std::string& method) {
    if (args.find(folder) != std::string::npos) return true;
    const std::string sn = std::to_string(snap);
    auto zeros_then = [&](const std::string& s, size_t v) {      // 0*SNAP
        std::vector<size_t> out;
        size_t z = v;
        while (z < s.size() && s[z] == '0') z++;
        for (size_t x = z + 1; x-- > v;)                         // 0* greedy, then backtrack
            if (s.compare(x, sn.size(), sn) == 0) out.push_back(x - v + sn.size());
        return out;
    };
    const bool sim_ok = flag_word(args, "--sim", [&](const std::string& s, size_t v) { return literal(s, v, sim); });
    const bool snap_ok = flag_word(args, "--snap", zeros_then);
    const bool grid_ok =
        flag_word(args, "--grid", [&](const std::string& s, size_t v) { return literal(s, v, std::to_string(grid)); });
    bool method_ok = true;
    if (method == "exact" || option_given(args, "--method"))
        method_ok = flag_word(args, "--method", [&](const std::string& s, size_t v) { return literal(s, v, method); });
    // --axis(?:\s+|=)[xy]\b
    bool axis_xy = false;
    for (size_t k = args.find("--axis"); k != std::string::npos && !axis_xy; k = args.find("--axis", k + 1)) {
        size_t j = k + 6;
        std::vector<size_t> starts;
        if (j < args.size() && args[j] == '=') starts.push_back(j + 1);
        size_t w = j;
        while (w < args.size() && py_space(args[w])) w++;
        if (w > j) starts.push_back(w);
        for (const size_t v : starts)
            if (v < args.size() && (args[v] == 'x' || args[v] == 'y') && (v + 1 == args.size() || !word_char(args[v + 1])))
                axis_xy = true;
    }
    bool out_given = false;
    for (const std::string o : {"-o", "--out"})
        for (size_t k = args.find(o); k != std::string::npos; k = args.find(o, k + 1))
            if ((k == 0 || py_space(args[k - 1])) && k + o.size() < args.size() &&
                (py_space(args[k + o.size()]) || args[k + o.size()] == '='))
                out_given = true;
    bool region = false;
    for (const std::string o : {"--window", "--range", "--nu", "--slices"}) region = region || option_given(args, o);
    return sim_ok && snap_ok && grid_ok && method_ok && !axis_xy && !out_given && !region;
}

// ------------------------------------------------------------------------------------------------ the Grids job
RunSpec::RunSpec() {
    const char* r = ::Env::value("LAMINA_DATA_ROOT");
    data_root = r ? r : "";
    fields = kDefaultFields;
    stack_fields = kStackDefaultFields;
}

void RunSpec::normalise() {
    if (quality.empty()) quality = kQualityDefault;
    favor = job_favor(*this);
    if (!one_of(kOutputs, output_)) output_ = "grids";
    if (stack_method != "exact" && stack_method != "point") stack_method = "exact";
    std::vector<std::string> known;
    for (const auto& f : kStackFields)
        if (contains(stack_fields, f.name)) known.push_back(f.name);
    stack_fields = known;
    advanced = advanced_object(clean_advanced(advanced, advanced_keys()));
}

RunSpec RunSpec::from_dict(const json::object& d) {
    RunSpec s;
    auto str = [&](const char* k, std::string& out) {
        if (const json::value* v = d.if_contains(k); v && v->is_string()) out = std::string(v->as_string());
    };
    auto boolean = [&](const char* k, bool& out) {
        if (const json::value* v = d.if_contains(k)) out = truthy(*v);
    };
    auto strs = [&](const char* k, std::vector<std::string>& out, bool& list_ok) {
        list_ok = true;
        if (const json::value* v = d.if_contains(k)) {
            if (!v->is_array()) {
                list_ok = false;
                return;
            }
            out.clear();
            for (const auto& x : v->as_array()) out.push_back(machine::py_str(x));
        }
    };
    bool ok = true;
    str("data_root", s.data_root);
    str("sim", s.sim);
    if (const json::value* v = d.if_contains("snapshots"); v && v->is_array()) {
        s.snapshots.clear();
        for (const auto& x : v->as_array())
            if (const auto i = runlog::py_int(x)) s.snapshots.push_back(*i);
    }
    str("estimator", s.estimator_);
    str("quality", s.quality);
    str("favor", s.favor);
    if (const json::value* v = d.if_contains("grid"))
        if (const auto i = runlog::py_int(*v)) s.grid = *i;
    strs("fields", s.fields, ok);
    str("run_mode", s.run_mode);
    boolean("caustics", s.caustics);
    boolean("caustic_cusps", s.caustic_cusps);
    str("slice_plane", s.slice_plane);
    boolean("slice_vel_grad", s.slice_vel_grad);
    str("scratch_dir", s.scratch_dir);
    str("output_prefix", s.output_prefix);
    str("tess_cache", s.tess_cache);
    boolean("keep_tess", s.keep_tess);
    boolean("brick_grids", s.brick_grids);
    boolean("mean_field_grids", s.mean_field_grids);
    str("mean_field_extra", s.mean_field_extra);
    str("stream_twins", s.stream_twins);
    str("density_weighted", s.density_weighted);
    boolean("start_over", s.start_over);
    str("output", s.output_);
    strs("stack_fields", s.stack_fields, ok);
    if (!ok && !d.at("stack_fields").is_array()) s.stack_fields = kStackDefaultFields;
    boolean("stack_columns", s.stack_columns);
    str("stack_method", s.stack_method);
    if (const json::value* v = d.if_contains("advanced")) s.advanced = *v;
    s.normalise();
    return s;
}

json::object RunSpec::to_dict() const {
    json::array snaps;
    for (const auto n : snapshots) snaps.emplace_back(n);
    json::object d;
    d["data_root"] = data_root;
    d["sim"] = sim;
    d["snapshots"] = snaps;
    d["estimator"] = estimator_;
    d["quality"] = quality;
    d["favor"] = favor;
    d["grid"] = grid;
    d["fields"] = str_array(fields);
    d["run_mode"] = run_mode;
    d["caustics"] = caustics;
    d["caustic_cusps"] = caustic_cusps;
    d["slice_plane"] = slice_plane;
    d["slice_vel_grad"] = slice_vel_grad;
    d["scratch_dir"] = scratch_dir;
    d["output_prefix"] = output_prefix;
    d["tess_cache"] = tess_cache;
    if (!keep_tess) d["keep_tess"] = false;     // (written only when off: the default's dict as before)
    if (!brick_grids) d["brick_grids"] = false;   // (the same)
    if (!mean_field_grids) d["mean_field_grids"] = false;
    if (!mean_field_extra.empty()) d["mean_field_extra"] = mean_field_extra;   // (written only when set)
    if (!stream_twins.empty()) d["stream_twins"] = stream_twins;               // (written only when set)
    if (!density_weighted.empty()) d["density_weighted"] = density_weighted;   // (written only when set)
    d["start_over"] = start_over;
    d["output"] = output_;
    d["stack_fields"] = str_array(stack_fields);
    d["stack_columns"] = stack_columns;
    d["stack_method"] = stack_method;
    const Advanced adv = job_advanced(*this);
    if (!adv.empty()) d["advanced"] = advanced_object(adv);
    return d;
}

std::string memory_key_of(const JobSpec& s, const std::vector<std::string>& ignore) {
    json::object d = s.to_dict();
    for (const auto& k : ignore) d.erase(k);
    if (d.contains("advanced")) {
        const auto refused = advanced_refused(s);
        json::object a;
        for (const auto& kv : d["advanced"].as_object()) {
            bool r = false;
            for (const auto& [k, why] : refused) r = r || k == kv.key();
            if (!r) a[kv.key()] = kv.value();
        }
        if (a.empty()) d.erase("advanced");
        else d["advanced"] = a;
    }
    return py_json_dumps(sorted(d));
}

std::string RunSpec::memory_key() const {
    return memory_key_of(*this, {"snapshots", "tess_cache", "keep_tess", "brick_grids", "mean_field_grids", "mean_field_extra", "start_over"});
}

double RunSpec::grid_gb() const {
    return grids_gb(grid, estimator_ == "ps" ? fields : dtfe_fields(fields), job_precision(*this), 3,
                    face_route_on(*this), stream_twins, estimator_ == "ps" ? density_weighted : std::string());
}

Problems RunSpec::problems() const {
    Problems out = root_problems(data_root);
    if (out.empty() && sim.empty()) out.emplace_back("error", "no simulation selected");
    else if (out.empty() && !is_dir(sim_path()))
        out.emplace_back("error", sim + " not found under " + expanded(data_root));
    if (snapshots.empty()) out.emplace_back("error", "no snapshots selected");
    if (grid < 8 || grid > 4096)
        out.emplace_back("error", "grid " + std::to_string(grid) + "^3 is outside 8..4096");
    auto add = [&](const Problems& p) { out.insert(out.end(), p.begin(), p.end()); };
    if (is_stack()) {
        add(stack_problems());
        return out;
    }
    add(scratch_problems(scratch_dir));
    add(run_option_problems(*this));
    add(advanced_problems(*this));
    if (estimator_ == "dtfe") {
        if (dtfe_fields(fields).empty())
            out.emplace_back("error",
                             "no field standard DTFE computes is ticked (the velocity dispersion is PS-DTFE's)");
        else if (contains(fields, "dispersion_a"))
            out.emplace_back("info", "the velocity dispersion is a phase-space field: standard DTFE leaves it out");
    }
    if (estimator_ == "ps") {
        add(ps_option_problems(*this));
        if (!slice_plane.empty() && !is_file(slice_plane))
            out.emplace_back("error", "slice file not found: " + slice_plane);
        bool bad = py_strip(output_prefix).empty();
        for (char c : output_prefix) bad = bad || c == '/' || py_space(c);
        if (bad) out.emplace_back("error", "output prefix must be a single word (no spaces or '/')");
    } else if (!slice_plane.empty() && !is_file(slice_plane)) {
        out.emplace_back("error", "slice file not found: " + slice_plane);
    }
    add(busy_problems());
    const double gb = grid_gb();
    int64_t slice_pts = 0;
    if (!slice_plane.empty()) {
        struct stat st;
        if (::stat(slice_plane.c_str(), &st) == 0) slice_pts = int64_t(st.st_size) / 24;
    }
    if (scratch_dir.empty() && gb + double(slice_pts) * 545e-9 > 40) {
        std::string m = "~" + fmt("%.0f", gb) + " GB of full-resolution grids";
        if (slice_pts)
            m += " + ~" + fmt("%.0f", double(slice_pts) * 545e-9) + " GB for " + fmt("%.0f", double(slice_pts) / 1e6) +
                 "M slice points";
        m += " will not fit next to the triangulation on 64 GB: set a scratch directory (bit-identical results, grids "
             "on disk)";
        if (!(estimator_ != "ps" || slice_pts)) m += ", or write a slice stack (Output), a few slices at a time";
        out.emplace_back("warning", m);
    }
    return out;
}

std::pair<std::vector<std::string>, Env> RunSpec::command() const {
    const QualityMode m = mode();
    Env env;
    env.set("LAMINA_DATA_ROOT", data_root);
    const int64_t part = job_partition(*this), conc = job_concurrency(*this);
    if (job_precision(*this) == "double") env.set("LAMINA_PRECISION", "double");
    if (part > 0) env.set("PARTITION", std::to_string(part) + " " + std::to_string(part) + " " + std::to_string(part));
    if (conc > 0) env.set("MAX_CONCURRENT", std::to_string(conc));
    if (!scratch_dir.empty()) env.set("SCRATCH_DIR", expanded(scratch_dir));
    env.update(run_option_env(*this));
    env.set("SCALAR_DATASET", "");
    std::vector<int64_t> sn = snapshots;
    std::sort(sn.begin(), sn.end());
    std::vector<std::string> snaps;
    for (const auto n : sn) snaps.push_back(std::to_string(n));
    std::vector<std::string> argv;
    const std::string repo = places().repo;
    if (estimator_ == "dtfe") {
        argv = {repo + "/scripts/run_dtfe.sh", "-s", sim, "-g", std::to_string(grid)};
        const auto df = dtfe_fields(fields);
        if (df != kDefaultFields) {
            std::string f;
            for (size_t k = 0; k < df.size(); k++) f += (k ? " " : "") + df[k];
            env.set("FIELDS", f);
        }
        if (!slice_plane.empty()) {
            env.set("SAMPLE_POINTS", slice_plane);
            env.set("PTS_VEL_GRAD", slice_vel_grad ? "1" : "0");
        }
        env.update(gpu_pin_env(m.gpu));
        env.set("LAMINA_RUN_MODE", run_mode);
        env.set("LAMINA_EXACT_AVERAGE", m.deposit == "exact" ? "1" : "0");
        env.set("LAMINA_RESUME", start_over ? "0" : "1");
        if (start_over) env.set("FORCE", "1");
        env.set("SUBSAMPLES", "");
        env.set("THREADS", "");
        env.set("FACE_GRADIENT", "");
        env.set("LAMINA_FACE_GRADIENT", "");
        if (m.gpu && *m.gpu) argv.push_back("-m");
        if (m.deposit == "exact") argv.push_back("-e");
        argv.insert(argv.end(), snaps.begin(), snaps.end());
        return {argv, env};
    }
    argv = {repo + "/scripts/run_ps_dtfe.sh", "-s", sim, "-g", std::to_string(grid)};
    if (m.deposit == "exact") {
        env.set("SUBSAMPLES", "");
    } else {
        argv.push_back("-n");
        argv.push_back(std::to_string(m.nsub));
    }
    if (m.gpu && *m.gpu) argv.push_back("-m");
    if (m.deposit == "exact") argv.push_back("-e");
    std::string f;
    for (size_t k = 0; k < fields.size(); k++) f += (k ? " " : "") + fields[k];
    env.set("FIELDS", f);
    env.set("PS_VERTEX_MASS", m.vertex_mass ? "1" : "0");
    env.set("PS_CAUSTICS", caustics ? "1" : "0");
    env.set("PS_CAUSTIC_CUSPS", caustic_cusps ? "1" : "0");
    env.set("FACE_GRADIENT", face_gradient_env(*this));
    env.set("LAMINA_FACE_GRADIENT", "");
    env.set("OUTPUT_PREFIX", output_prefix);
    env.update(ps_run_env(*this));
    env.update(ps_exact_env(m.deposit == "exact"));
    if (!slice_plane.empty()) {
        env.set("SAMPLE_POINTS", slice_plane);
        env.set("PTS_VEL_GRAD", slice_vel_grad ? "1" : "0");
    }
    argv.insert(argv.end(), snaps.begin(), snaps.end());
    return {argv, env};
}

std::string RunSpec::shell_line() const {
    const auto [argv, env] = command();
    return shell(argv, env);
}

Step RunSpec::check_step() const {
    auto [argv, env] = command();
    env.set("AUTO_TUNE_REPORT", "1");
    return Step{"memory check " + sim, argv, env, "", ""};
}

std::vector<Step> RunSpec::steps() const {
    if (is_stack()) return stack_steps();
    const auto [argv, env] = command();
    std::string label = name_of(argv[0]) + " ";
    const size_t first = argv.size() - snapshots.size();
    for (size_t k = first; k < argv.size(); k++) label += (k > first ? " " : "") + argv[k];
    return {Step{label, argv, env, "", ""}};
}

std::string RunSpec::stack_dir(int64_t snap) const {
    const std::string kind = stack_method == "exact" ? "exact_stack" : "pointeval_stack";
    return join(join(sim_path(), "snapdir_" + snap3(snap)),
                kind + "_z" + std::to_string(grid) + "x" + std::to_string(grid));
}

namespace {
int stack_bytes_of(const std::string& n) {
    for (const auto& f : kStackFields)
        if (n == f.name) return f.bytes;
    return 0;
}
int stack_cell_bytes(const std::string& n) {
    static const std::map<std::string, int> m = {{"density", 24},    {"streams", 0},   {"caustic", 6},
                                                 {"velocity", 46},   {"dispTrace", 115}, {"velDiv", 262}};
    return m.count(n) ? m.at(n) : 0;
}
std::string stack_file(const std::string& n) {
    static const std::map<std::string, std::string> m = {
        {"density", "density.f32"},   {"streams", "streams.u16"},     {"caustic", "caustic.u8"},
        {"velocity", "velocity.f32"}, {"dispTrace", "dispTrace.f32"}, {"velDiv", "velDiv.f32"}};
    return m.at(n);
}
double disk_free(const std::string& p) {
    struct statvfs st;
    if (::statvfs(p.c_str(), &st) != 0) return -1;
    return double(st.f_bavail) * double(st.f_frsize);
}
}  // namespace

int64_t RunSpec::stack_bytes() const {
    int64_t b = 0;
    for (const auto& n : stack_fields) b += stack_bytes_of(n);
    return grid * grid * grid * b;
}

bool RunSpec::stack_sweeps() const {
    // ('lamina stack' sweep_wanted, with the options stack_command gives it)
    if (stack_method != "exact" || job_partition(*this) > 0) return false;
    const QualityMode m = mode();
    if (m.favor == "speed" || (m.gpu && *m.gpu)) return false;
    for (const auto& n : stack_fields)
        if (n != "density" && n != "streams" && n != "caustic") return false;
    return true;
}

int64_t RunSpec::stack_slices_per_run() const {
    double cell = stack_cell_bytes("density");
    for (const auto& n : stack_fields)
        if (n != "density") cell += stack_cell_bytes(n);
    // (the stack tool's own slices while the next run computes: the velocity's 12 bytes a cell, else 4)
    const double per_slice = double(grid * grid) * (cell * 1.25 + (contains(stack_fields, "velocity") ? 12 : 4));
    double ram = machine_ram_gb() * 1e9;
    if (ram == 0) ram = 16e9;
    // Python's float floor division (CPython float_floor_div)
    const double a = 0.45 * ram, b = per_slice;
    double mod = std::fmod(a, b), div = (a - mod) / b;
    if (mod != 0 && ((b < 0) != (mod < 0))) div -= 1.0;
    double fl = std::floor(div);
    if (div - fl > 0.5) fl += 1.0;
    const int64_t fit = int64_t(fl);
    return std::max<int64_t>(1, std::min<int64_t>(std::min<int64_t>(128, grid), fit));
}

int64_t RunSpec::stack_run_bytes() const {
    if (stack_method != "exact" || stack_sweeps()) return 0;       // (a sweep writes straight into the stack)
    const int64_t words = 2 + contains(stack_fields, "caustic") + 3 * contains(stack_fields, "velocity") +
                          7 * contains(stack_fields, "dispTrace") + 9 * contains(stack_fields, "velDiv");
    return 2 * stack_slices_per_run() * grid * grid * 4 * words;   // (two runs' grids at once: one stored, one written)
}

std::vector<RunSpec::StackRow> RunSpec::stack_plan() const {
    std::vector<StackRow> out;
    const int64_t total = stack_bytes();
    std::set<int64_t> u(snapshots.begin(), snapshots.end());
    const std::set<std::string> want(stack_fields.begin(), stack_fields.end());
    for (const auto n : u) {
        StackRow r;
        r.snap = n;
        r.dir = stack_dir(n);
        r.state = stack_state(r.dir);
        const auto& st = r.state;
        if (!st) {
            r.status = "new";
            r.left = total;
        } else if (st->error) {
            r.status = "unreadable";
        } else if (st->method != stack_method || st->slices != grid || st->nu != grid || st->nv != grid ||
                   std::set<std::string>(st->fields.begin(), st->fields.end()) != want) {
            r.status = "other";
        } else {
            const int64_t left = st->slices - st->written;
            r.status = left ? "continue" : "complete";
            // Python's floor division of (possibly negative) integers
            const int64_t num_ = total * left, den = std::max<int64_t>(1, st->slices);
            r.left = num_ / den - ((num_ % den != 0) && ((num_ < 0) != (den < 0)));
        }
        if (stack_columns && (r.status == "new" || r.status == "continue" || r.status == "complete")) {
            bool all = true;
            for (const auto& f : stack_fields) all = all && is_file(join(r.dir, stack_file(f) + ".cols"));
            if (r.status != "complete" || !all) r.columns = total;
        }
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<std::string> RunSpec::stack_fields_of(int64_t snap) const {
    const auto st = stack_state(stack_dir(snap));
    if (st && !st->error &&
        std::set<std::string>(st->fields.begin(), st->fields.end()) ==
            std::set<std::string>(stack_fields.begin(), stack_fields.end()))
        return st->fields;
    return stack_fields;
}

std::pair<std::vector<std::string>, Env> RunSpec::stack_command(int64_t snap) const {
    const QualityMode m = mode();
    const bool exact = stack_method == "exact";
    Env env;
    env.set("LAMINA_DATA_ROOT", data_root);
    env.update(gpu_pin_env(exact ? m.gpu : std::nullopt));
    const double budget = job_memory_budget(*this);
    if (budget > 0) env.set("LAMINA_MEM_BUDGET_GB", g_text(budget));
    std::vector<std::string> argv = {places().repo + "/lamina", "stack", "--sim", sim, "--snap", std::to_string(snap),
                                     "--method", stack_method, "--grid", std::to_string(grid), "--fields"};
    for (const auto& f : stack_fields_of(snap)) argv.push_back(f);
    argv.push_back("--run-mode");
    argv.push_back(run_mode);
    if (!exact) {
        const int64_t part = job_partition(*this);
        if (part > 0) {
            argv.push_back("--partition");
            argv.push_back(std::to_string(part));
        }
        if (!tess_cache.empty()) {
            argv.push_back("--cache");
            argv.push_back(expanded(tess_cache));
        }
        return {argv, env};
    }
    if (m.favor == "speed" || (m.gpu && *m.gpu)) {
        argv.push_back("--favor");
        argv.push_back("speed");
        if (m.gpu && *m.gpu && m.gpu_share == "1") {
            argv.push_back("--gpu-share");
            argv.push_back("1");
        }
    } else if (m.gpu && !*m.gpu) {
        argv.push_back("--favor");
        argv.push_back("accuracy");
    }
    const int64_t part = job_partition(*this), conc = job_concurrency(*this);
    if (part > 0) {
        argv.push_back("--partition");
        argv.push_back(std::to_string(part));
    }
    if (conc > 0) {
        argv.push_back("--max-concurrent");
        argv.push_back(std::to_string(conc));
    }
    if (!tess_cache.empty()) {
        argv.push_back("--cache");
        argv.push_back(expanded(tess_cache));
    }
    return {argv, env};
}

std::vector<Step> RunSpec::stack_steps() const {
    std::vector<Step> out;
    std::set<int64_t> u(snapshots.begin(), snapshots.end());
    for (const auto n : u) {
        const auto [argv, env] = stack_command(n);
        const std::string label =
            std::string(stack_method == "exact" ? "exact" : "point") + " stack " + sim + " " + snap3(n);
        out.push_back(Step{label, argv, env, "", ""});
        if (stack_columns)
            out.push_back(Step{"column copy " + sim + " " + snap3(n), {places().repo + "/lamina", "columns", stack_dir(n)},
                               Env(), "", label});
    }
    return out;
}

Problems RunSpec::stack_problems() const {
    Problems out = run_option_problems(*this);
    const auto ap = advanced_problems(*this);
    out.insert(out.end(), ap.begin(), ap.end());
    if (estimator_ != "ps") out.emplace_back("error", "a slice stack is PS-DTFE's: choose PS-DTFE");
    if (quality == "fast" && stack_method == "exact")
        out.emplace_back("error", "a stack of exact cell averages needs Exact: choose Exact, or Point values");
    if (stack_fields.empty()) out.emplace_back("error", "no stack fields ticked");
    if (!binary_built("ps")) out.emplace_back("error", "PS-DTFE is not built (" + build_hint() + ")");
    auto with_busy = [&] {
        const auto b = busy_problems();
        out.insert(out.end(), b.begin(), b.end());
        return out;
    };
    if (sim.empty() || snapshots.empty() || !root_ok(data_root) || !is_dir(sim_path())) return with_busy();
    std::vector<int64_t> missing;
    std::set<int64_t> u(snapshots.begin(), snapshots.end());
    for (const auto n : u)
        if (!is_file(join(join(sim_path(), "snapdir_" + snap3(n)), "combined_" + snap3(n) + ".hdf5")))
            missing.push_back(n);
    if (!missing.empty())
        out.emplace_back("error", "no merged snapshot (combined_NNN.hdf5) for " + snaps_text(missing) +
                                      ": merge it on the Data tab");
    const auto plan = stack_plan();
    const auto writers = stack_writers();
    for (const auto& r : plan) {
        const std::string where = "snapshot " + snap3(r.snap) + ": " + name_of(r.dir);
        std::optional<int64_t> busy;
        for (const auto& [pid, args] : writers)
            if (!busy && writes_stack(args, sim, r.snap, grid, r.dir, stack_method)) busy = pid;
        if (busy) {
            out.emplace_back("error", where + " is being written now by another run (pid " + std::to_string(*busy) +
                                          ", started outside this window): wait for it to finish, or stop it first");
            continue;
        }
        const auto& st = r.state;
        if (r.status == "unreadable") {
            out.emplace_back("error", where + ": its stack.json cannot be read (" + *st->error + "); move the folder away");
        } else if (r.status == "other") {
            const bool same = st->method == stack_method && st->slices == grid && st->nu == grid && st->nv == grid;
            std::string fl;
            for (size_t k = 0; k < st->fields.size(); k++) fl += (k ? ", " : "") + st->fields[k];
            out.emplace_back("error", where + " holds " +
                                          (same ? "other fields (" + fl + "): tick those to continue it" : "another stack") +
                                          ", or move the folder away (it is never overwritten)");
        } else if (r.status == "continue") {
            out.emplace_back("info", where + ": " + std::to_string(st->written) + " of " + std::to_string(st->slices) +
                                         " slices written; the job continues it");
        } else if (r.status == "complete") {
            out.emplace_back("info", where + " is complete: nothing to compute" +
                                         (r.columns ? std::string(", only its column copy") : std::string()));
        }
    }
    int64_t need = 0;
    for (const auto& r : plan) need += r.left + r.columns;
    if (need) {
        const double free = disk_free(sim_path());
        const double margin = (2.0 + 5.0 * stack_columns) * 1e9;
        if (free >= 0 && double(need) + margin > free)
            out.emplace_back("error", "not enough free disk: the stacks need " + size_gb(double(need)) + " more (+" +
                                          fmt("%.0f", margin / 1e9) + " GB), " + size_gb(free) +
                                          " is free on the data disk");
        else if (free >= 0 && double(need) + margin + double(stack_run_bytes()) > free)
            out.emplace_back("warning", "the disk is nearly full: each run also writes about " +
                                            size_gb(double(stack_run_bytes())) +
                                            " of grids into the stack folder before they are copied in, so the last "
                                            "runs may not fit");
    }
    if (run_mode != "performance")
        out.emplace_back("info", "Machine use " + run_mode +
                                     (stack_sweeps() ? ": a large stack is a long run; Performance gives it every core"
                                                     : ": a whole stack runs for hours (4096\xC2\xB3: a day or more); "
                                                       "Performance gives it every core"));
    return with_busy();
}

std::string RunSpec::stack_estimate() const {
    std::vector<StackRow> plan;
    if (!sim.empty() && root_ok(data_root) && is_dir(sim_path())) plan = stack_plan();
    const size_t n = std::set<int64_t>(snapshots.begin(), snapshots.end()).size();
    std::string text = "slice stack " + std::to_string(grid) + kCube + ", " + size_gb(double(stack_bytes())) +
                       " per snapshot" + (stack_columns ? " (+ its column copy)" : "") +
                       (stack_sweeps()          ? std::string(", in one run")
                        : stack_method == "exact" ? ", " + std::to_string(stack_slices_per_run()) + " slices per run"
                                                : std::string(", point values"));
    const std::string sep = "   \xC2\xB7   ";
    if (!plan.empty()) {
        int64_t need = 0;
        for (const auto& r : plan) need += r.left + r.columns;
        const double free = disk_free(sim_path());
        const std::string free_text = free >= 0 ? ", " + size_gb(free) + " free" : "";
        text += need ? sep + size_gb(double(need)) + " to write" + free_text : sep + "complete";
        if (n == 1) text += sep + "into snapdir_" + snap3(plan[0].snap) + "/" + name_of(plan[0].dir);
    }
    return text + sep + std::to_string(n) + " snapshot" + (n != 1 ? "s" : "");
}

std::string RunSpec::summary() const {
    const std::string mode_text = run_mode == "balanced" ? "" : ", " + run_mode;
    std::string quality_text = ", " + quality_name(one_of(kQualities, quality) ? quality : kQualityDefault);
    const std::string fav = mode().favor;
    if (!fav.empty()) quality_text += " (" + favor_name(fav) + ")";
    const std::string est = estimator_ == "ps" ? "PS-DTFE" : "DTFE";
    const std::string sep = " \xC2\xB7 ";
    return "Grids" + sep + sim + sep + snaps_text(snapshots) + sep + est + (is_stack() ? " slice stack" : "") + " " +
           std::to_string(grid) + kCube + quality_text + mode_text;
}

}  // namespace lamina::jobs
