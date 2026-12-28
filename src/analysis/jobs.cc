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
#include <filesystem>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

#include "ascii.h"
#include "preset_needs.h"
#include "proc.h"
#include "tess_cache.h"
#include "tng_columns.h"
#include "util.h"
#include "../env_knobs.h"
#include "../memory_budget.h"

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
    {"caustic", "fold cells", 1},          {"velocity", "velocity", 12},
    {"dispTrace", "velocity dispersion", 4}, {"velDiv", "velocity divergence", 4}};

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
std::shared_future<std::string> g_python;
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

void find_python_in_background() {
    std::promise<std::string> found;
    g_python = found.get_future().share();
    std::thread([found = std::move(found)]() mutable { found.set_value(find_analysis_python()); }).detach();
}
std::string python_place(bool wait) {
    if (!g_python.valid()) return places().python;
    const std::shared_future<std::string> found = g_python;
    return wait || found.wait_for(std::chrono::seconds(0)) == std::future_status::ready ? found.get() : "";
}

std::string quality_name(const std::string& q) { return q == "fast" ? "Sampled" : q == "smooth" ? "Smooth" : "Exact"; }

std::string advanced_row(const std::string& key) {
    static const std::map<std::string, std::string> m = {
        {"gpu", "Device"}, {"nsub", "Samples per cell axis"}, {"smooth_sites", "Sites per spacing"}, {"face_gradient", "Velocity derivatives"},
        {"partition", "Partitions per axis"}, {"max_concurrent", "Tessellations at once"},
        {"mem_budget_gb", "Memory budget (GB)"}, {"parallel_triangulation", "Parallel tessellation"},
        {"ordered_merge", "Merge order"}, {"precision", "Precision"}};
    return m.at(key);
}
std::string advanced_name(const std::string& key) {
    static const std::map<std::string, std::string> m = {
        {"gpu", "Device"}, {"nsub", "Samples"}, {"smooth_sites", "Sites per spacing"}, {"face_gradient", "Velocity derivatives"},
        {"partition", "Partitions"}, {"max_concurrent", "Tessellations at once"},
        {"mem_budget_gb", "Memory budget"}, {"parallel_triangulation", "Parallel tessellation"},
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
std::string detail::not_built(const std::string& estimator, const std::string& precision, int dim) {
    // (Settings builds no double-precision 2D programs)
    return binary_name(estimator, precision, dim) + " is not built: " + (precision == "double" && dim == 2 ? "choose single precision" : "open Settings");
}
std::string detail::objdir(const std::string& estimator, const std::string& precision, int dim) {
    return join(places().repo, std::string(estimator == "ps" ? "o_ps" : "o") + (dim == 2 ? "_2d" : "") +
                                   (precision == "double" ? "_d" : ""));
}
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
    return physical_memory_bytes() / gb::kMemory;   // (or a batch job's or container's smaller limit)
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
    else if (key != "smooth_sites") return std::nullopt;
    const double x = *runlog::py_float(v);
    if (key == "smooth_sites") return 1 <= x && x <= 4 ? std::optional<json::value>(x) : std::nullopt;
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

bool one_run_stack(const JobSpec& s) {
    const auto* r = dynamic_cast<const RunSpec*>(&s);
    return r && r->is_stack() && r->stack_sweeps();
}

std::string refusal(const JobSpec& s, const std::string& key, const json::value& value, const std::string& deposit) {
    static const std::map<std::string, std::string> stack_refused = {
        {"nsub", "not for slice stacks"},
        {"face_gradient", "not for slice stacks"},
        {"parallel_triangulation", "not for slice stacks"},
        {"ordered_merge", "not for slice stacks"},
        {"precision", "slice stacks are single precision"}};
    static const std::map<std::string, std::string> smooth_refused = {
        {"nsub", "Smooth uses no samples"},
        {"partition", "not with Smooth"},
        {"max_concurrent", "not with Smooth"},
        {"face_gradient", "not with Smooth"},
        {"parallel_triangulation", "not with Smooth"},
        {"ordered_merge", "not with Smooth"}};
    const std::string est = s.estimator();
    const int dim = s.dim();
    const bool ps = est == "ps";
    if (s.smooth() && smooth_refused.count(key)) return smooth_refused.at(key);
    if (key == "smooth_sites" && !s.smooth()) return "Smooth only";
    if (stack_refused.count(key) && s.output() == "stack") return stack_refused.at(key);
    if (key == "max_concurrent" && one_run_stack(s)) return "the stack is made in one run";
    if (key == "gpu") {
        const auto named = s.extra_device_flags();
        if (is_false(value) && !named.count("--gpu")) return "";
        if (s.smooth()) return "Smooth runs on the CPU";
        if (!named.empty()) return "set in Extra options";
        if (dim == 2) return "2D runs on the CPU";
        if (!job_gpu_built(s)) return "this build has no GPU";
        if (value.is_string() && value.as_string() == kDeviceMixed) {
            if (!ps) return "standard DTFE runs on one device";
            if (job_precision(s) == "double") return "needs single precision";
            if (deposit != "exact") return "needs Exact";
        }
        return "";
    }
    if (key == "nsub") {
        if (!ps) return "PS-DTFE only";
        return deposit == "exact" ? "Exact uses no samples" : "";
    }
    if (key == "face_gradient") {
        if (!ps) return "PS-DTFE only";
        if (dim == 2) return "3D only";
        if (const auto r = s.extra_names_route(); r && *r) return "set in Extra options";
        if (truthy(value) && deposit != "exact") return "needs Exact";
        if (truthy(value) && s.halo_release() > 0) return "not with halo release";
        return "";
    }
    if (key == "parallel_triangulation") {
        if (!ps) return "PS-DTFE only";
        if (dim == 2) return "3D only";
        return tbb_built(job_precision(s), dim) ? "" : "this build has no TBB";
    }
    if (key == "ordered_merge") {
        if (!ps) return "PS-DTFE only";
        if (const auto r = s.extra_names_merge(); r && *r) return "set in Extra options";
        return "";
    }
    if (key == "precision")
        return binary_built(est, "double", dim) ? "" : dim == 2 ? binary_name(est, "double", dim) + " is not built"
                                                                : "open Settings to build " + binary_name(est, "double", dim);
    return "";
}

namespace {
// PS-DTFE's Exact deposit stays on the CPU: the quicker device for it, in double precision
bool exact_on_cpu(const JobSpec& s, const std::string& deposit) {
    return s.estimator() == "ps" && s.dim() != 2 && deposit == "exact" && job_precision(s) == "single" &&
           gpu_built("ps", "single", 3) && s.extra_device_flags().empty();
}
}  // namespace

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
    if (!gpu_passed && exact_on_cpu(s, mode.deposit)) mode.gpu = false;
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
double job_smooth_sites(const JobSpec& s) {
    const auto v = passed(s, "smooth_sites");
    return v ? *runlog::py_float(*v) : 0.0;
}
void prefix_of_quality(std::string& prefix, const JobSpec& s) {
    if (prefix == "ps_output" && s.smooth()) prefix = "ps_smooth";
    else if (prefix == "ps_smooth" && !s.smooth()) prefix = "ps_output";
}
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
    } else if (key == "smooth_sites") {
        values = {1.0, 1.5, 3.0};
        if (const double own = job_smooth_sites(s); own > 0 && own != 1.0 && own != 1.5 && own != 3.0) values.emplace_back(own);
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
        else if (k == "smooth_sites") shown = s.smooth();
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
    return k == "nsub" || k == "smooth_sites" || k == "partition" || k == "max_concurrent" || k == "mem_budget_gb";
}
std::string value_words(const std::string& key, const json::value& v) {
    const std::string text = advanced_value_text(key, v);
    if (key == "mem_budget_gb") return text + " GB";
    if (key == "gpu" || in_range_key(key)) return text;
    return ascii::lower(text);
}
}  // namespace

std::string advanced_text(const JobSpec& s) {
    std::string out;
    for (const auto& [k, v] : job_advanced(s)) out += (out.empty() ? "" : "; ") + advanced_name(k) + ": " + value_words(k, v);
    return out;
}

namespace {
// what the memory checks of these settings planned, where they agree ('' otherwise)
std::string planned_count(const JobSpec& s, const char* what, const json::object* checks) {
    const json::value* recs = checks ? checks->if_contains(s.memory_key()) : nullptr;
    if (!recs || !recs->is_object()) return "";
    std::set<int64_t> found;
    for (const auto& kv : recs->as_object())
        if (const json::value* n = kv.value().is_object() ? kv.value().as_object().if_contains(what) : nullptr)
            if (const auto i = runlog::py_int(*n)) found.insert(*i);
    return found.size() == 1 ? std::to_string(*found.begin()) : "";
}
}  // namespace

std::string automatic_text(const JobSpec& s, const std::string& key, const json::object* checks) {
    auto other = s.clone();
    json::object rest;
    for (const auto& [k, v] : job_advanced(s))
        if (k != key) rest[k] = v;
    other->advanced = rest;
    const QualityMode m = other->mode();
    const std::string a = "Automatic: ";
    if (key == "nsub") return m.deposit == "exact" ? "Exact uses no samples" : a + std::to_string(m.nsub);
    if (key == "smooth_sites") return a + "2";
    if (key == "max_concurrent" && one_run_stack(*other)) return refusal(*other, key, nullptr, m.deposit);
    if (key == "partition" || (key == "max_concurrent" && s.estimator() == "ps")) {
        const std::string n = planned_count(*other, key == "partition" ? "partition" : "mc", checks);
        return n.empty() ? "" : a + n;
    }
    if (key == "mem_budget_gb") {
        const auto* run = dynamic_cast<const RunSpec*>(&s);
        // (a simulated computer has no other programs: auto_tune.h)
        const double free = ::Env::real("LAMINA_RAM_GB", 0.0) > 0 ? -1.0 : available_memory_bytes();
        return a + gb::memory(run && run->is_stack() ? run->stack_room()
                                                     : memory_budget::automatic(physical_memory_bytes(), free > 0 ? free : -1.0));
    }
    return key == "precision" ? a + "single" : "";
}

void keep_run_count(JobSpec& s, const runlog::RunRecord& rec) {
    if (s.smooth())
        if (const auto sites = runlog::py_float(json::value(rec.word_after("--ps-smooth-sites"))); sites) {
            json::object o = s.advanced.is_object() ? s.advanced.as_object() : json::object();
            o["smooth_sites"] = *sites;
            s.advanced = advanced_object(clean_advanced(o, s.advanced_keys()));
            return;
        }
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
    Problems out;
    for (const auto& [k, why] : advanced_refused(s)) out.emplace_back("warning", advanced_name(k) + ": ignored (" + why + ")");
    const double budget = job_memory_budget(s), ram = machine_ram_gb();
    if (budget != 0 && ram != 0 && budget > ram)
        out.emplace_back("warning", "Memory budget " + g_text(budget) + " GB is over the " + gb::memory(ram * gb::kMemory) +
                                        " of this computer");
    return out;
}

// ------------------------------------------------------------------------------------------------ routes and checks
bool face_gradient_applies(const JobSpec& s) {
    const QualityMode m = s.mode();
    return m.deposit == "exact" && !(s.halo_release() > 0) && s.dim() == 3;
}
std::string face_gradient_env(const JobSpec& s) {
    if (s.smooth()) return "";                                                 // (the sheet has a gradient of its own)
    if (!s.mode().face_gradient) return "0";
    return face_gradient_applies(s) ? "1" : "";
}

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
            out.emplace_back("info", "Sampled: the velocity derivatives are stream averages");
        else if (m.face_gradient)
            out.emplace_back("info", "Halo release or 2D: the velocity derivatives are stream averages");
    }
    if (m.deposit != "exact" && s.caustics)
        out.emplace_back("info", "Sampled: some fold cells get no caustic class");
    return out;
}

Problems ps_option_problems(const JobSpec& s) {
    Problems out;
    if (s.fields.empty()) out.emplace_back("error", "Tick at least one field");
    if (s.caustic_cusps && !s.caustics) out.emplace_back("error", "Cusps need caustics: choose them under Caustics");
    const auto q = quality_problems(s);
    out.insert(out.end(), q.begin(), q.end());
    return out;
}

Problems smooth_problems(const JobSpec& s, bool slice) {
    Problems out;
    if (s.quality != "smooth") return out;
    if (s.estimator() != "ps") return {{"error", "Smooth needs PS-DTFE"}};
    if (slice) out.emplace_back("error", "Smooth takes no hi-res slice: choose Exact, or no slice");
    if (s.caustic_cusps) out.emplace_back("error", "Smooth marks no cusps: choose folds");
    if (!s.density_weighted.empty()) out.emplace_back("error", "Smooth writes no density-weighted fields: untick them");
    return out;
}

Env smooth_env(const JobSpec& s) {
    Env env;
    if (!s.smooth()) return env;
    env.set("PS_ELEMENTS", "smooth");
    if (const double sites = job_smooth_sites(s); sites > 0) env.set("PS_SMOOTH_SITES", g_text(sites));
    return env;
}

Problems run_option_problems(const JobSpec& s) {
    Problems out;
    if (!one_of(kQualities, s.quality)) out.emplace_back("error", "Quality: choose Exact, Smooth or Sampled");
    if (!one_of(kRunModes, s.run_mode)) out.emplace_back("error", "Machine use: unknown value " + s.run_mode);
    if (const char* omp = std::getenv("OMP_NUM_THREADS"); omp && *omp)
        out.emplace_back("info", std::string("The environment fixes the threads at ") + omp + ", whatever the machine use");
    for (const std::string& folder : {s.tess_cache, s.keep_tess ? s.tess_folder : std::string()}) {
        if (folder.empty()) continue;
        const std::string d = expanded(folder);
        if (canonical_path(d).find("Mobile Documents") != std::string::npos)
            out.emplace_back("error", "The tessellation folder is on iCloud Drive: choose a folder on a local disk");
        else if (!is_dir(d) && s.is_custom() && !s.tess_cache.empty())       // (the kept ones' is made)
            out.emplace_back("error", "The tessellation folder does not exist: " + d);
    }
    return out;
}

Problems tng_problems(const JobSpec& s, const std::string& sim_path, const std::vector<int64_t>& snapshots, bool several) {
    const std::string sim = std::filesystem::path(sim_path).filename().generic_string();
    const bool dark = sim.size() >= 5 && sim.compare(sim.size() - 5, 5, "-Dark") == 0;
    std::vector<int64_t> lack;
    for (const int64_t n : std::set<int64_t>(snapshots.begin(), snapshots.end())) {
        const std::string folder = join(sim_path, "snapdir_" + snap3(n));
        if (s.tng_fields.empty() || !is_dir(folder)) continue;
        const std::vector<std::string> there = tng_columns_beside(folder);
        bool all = true;
        for (const TngField& f : tng_fields())
            if (contains(words(s.tng_fields), std::string(f.name)) && !(dark && f.type == 0)) all = all && contains(there, std::string(f.name));
        if (!all) lack.push_back(n);
    }
    if (lack.empty()) return {};
    return {{"warning", "TNG's own fields: columns missing for " + snapshots_text(lack) + (several ? " of " + sim : "")}};
}

Problems fates_problems(const JobSpec& s, const std::string& sim_path, const std::vector<int64_t>& snapshots, const std::string& prefix, bool several) {
    if (!explore::needs::has(s.tables, explore::needs::kFates) || snapshots.empty()) return {};
    std::set<int64_t> there(snapshots.begin(), snapshots.end());
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(sim_path, ec))
        if (const std::string d = e.path().filename().generic_string(); d.rfind("snapdir_", 0) == 0 && is_file(join(sim_path, d + "/" + prefix + ".a_den")))
            there.insert(std::atoll(d.c_str() + 8));
    const std::string of = several ? " of " + std::filesystem::path(sim_path).filename().generic_string() : "";
    if (there.size() == 1) return {{"warning", "Void fates: tick a second snapshot" + of}};
    // (some minutes each at 910^3 particles)
    if (const size_t passes = snapshots.size() * there.size(); passes >= 100)
        return {{"info", "Void fates: " + std::to_string(passes) + " passes through the snapshots" + of + ", after the grids"}};
    return {};
}

// the steps after a good run: the drivers' knobs
Env after_run_env(const JobSpec& s) {
    Env env;
    if (s.keep_tess) env.set("KEEP_TESSELLATION", "1");                        // (off: the drivers' default)
    if (s.keep_tess && !s.tess_folder.empty()) env.set("TESSELLATION_FOLDER", expanded(s.tess_folder));
    if (!s.brick_grids) env.set("BRICK_GRIDS", "0");                           // (on: the drivers' default)
    if (!s.mean_field_grids) env.set("MEAN_FIELD_GRIDS", "0");                 // (on: the drivers' default)
    if (!s.mean_field_extra.empty()) env.set("MEAN_FIELD_EXTRA", s.mean_field_extra);
    if (!s.tng_fields.empty()) env.set("TNG_FIELDS", s.tng_fields);
    if (!s.tables.empty()) env.set("EXPLORE_TABLES", s.tables);
    return env;
}

Env run_option_env(const JobSpec& s) {
    Env env;
    const double budget = job_memory_budget(s);
    if (budget > 0) env.set("LAMINA_MEM_BUDGET_GB", g_text(budget));
    if (!s.tess_cache.empty()) env.set("TESSELLATION_CACHE", expanded(s.tess_cache));
    if (s.is_custom()) return env;                                             // (CustomSpec::steps: the step after the run)
    env.update(after_run_env(s));
    if (!s.stream_twins.empty() && s.estimator() == "ps" && !s.smooth()) env.set("PS_STREAM_TWINS", s.stream_twins);
    if (!s.density_weighted.empty() && s.estimator() == "ps")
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
        return {{"error", "No data folder: choose one in Settings"}};
    const std::string root = expanded(data_root);
    if (is_dir(root)) return {};
    return {{"error", "Data folder not found: " + root + ". Is its disk connected?"}};
}

Problem no_sim_problem(const std::string& sim) {
    return {"error", sim + " is not in the data folder: get it on the Data tab"};
}

Problems sim_problems(const std::string& data_root, const std::string& sim) {
    if (Problems out = root_problems(data_root); !out.empty()) return out;
    if (sim.empty() && simulations(data_root).empty()) return {{"hint", "No simulation in the data folder: get one on the Data tab"}};
    if (sim.empty()) return {{"hint", "Choose a simulation"}};
    if (!is_dir(sim_dir(sim, data_root))) return {no_sim_problem(sim)};
    return {};
}

Problems busy_problems(double need_gb, double room_gb) {
    const auto procs = machine::dtfe_processes();
    Problems out;
    const double free = available_memory_bytes();
    if (procs.busy()) {
        std::set<std::string> programs;
        for (const auto* list : {&procs.runs, &procs.tools})
            for (const auto& p : *list) programs.insert(p.name);
        std::string names;
        for (const auto& name : programs) names += (names.empty() ? "" : ", ") + name;
        out.emplace_back(need_gb > 0 ? "warning" : "info",
                         names + (programs.size() > 1 ? " are running: " : " is running: ") + gb::memory(free) + " free" +
                             (need_gb > 0 ? ", this run needs ~" + gb::memory(need_gb * gb::kMemory) : std::string()));
    }
    double held = 0;
    for (const auto& p : procs.servers) held += p.gb.value_or(0);
    if (need_gb > 0 && held > 0) {
        const bool enough = !procs.busy() && need_gb <= room_gb + held;
        out.emplace_back(enough ? "warning" : "info",
                         "Explore's tessellation holds " + gb::memory(held * gb::kMemory) +
                             (enough ? ", this run needs ~" + gb::memory(need_gb * gb::kMemory) : std::string()) + ": unload it on Explore's Zoom page");
    }
    return out;
}

Problems scratch_problems(const std::string& scratch_dir) {
    if (scratch_dir.empty()) return {};
    const std::string sd = expanded(scratch_dir);
    if (!is_dir(sd)) return {{"error", "Scratch folder not found: " + sd + ". Choose another in Settings"}};
    if (canonical_path(sd).find("Mobile Documents") != std::string::npos)
        return {{"error", "The scratch folder is on iCloud Drive: choose a folder on a local disk"}};
    return {};
}

Problems precision_problems(const std::string& estimator, const std::string& precision, int dim) {
    if (precision != "single" && precision != "double")
        return {{"error", "Precision: unknown value " + precision}};
    if (precision == "double" && !binary_built(estimator, "double", dim)) return {{"error", not_built(estimator, "double", dim)}};
    return {};
}

Problems detail::binary_problems(const std::string& estimator, const std::string& precision) {
    if (precision != "single" || binary_built(estimator)) return {};
    return {{"error", not_built(estimator)}};
}

Problems detail::initial_position_problems(const std::string& sim_path, const std::vector<int64_t>& snaps) {
    const char* file = ::Env::value("PS_LAGRANGIAN_INPUT");      // (the run scripts' own knob)
    if (is_file(file ? std::string(file) : join(sim_path, "combined_ics.hdf5"))) return {};
    std::vector<int64_t> missing;
    for (const auto n : std::set<int64_t>(snaps.begin(), snaps.end()))
        if (hdf5_has(join(join(sim_path, "snapdir_" + snap3(n)), "combined_" + snap3(n) + ".hdf5"), "InitialCoordinates") == std::optional<bool>(false))
            missing.push_back(n);
    if (missing.empty()) return {};
    return {{"later", "No initial positions for " + name_of(sim_path) + " " + snaps_text(missing) +
                          ": download the initial conditions"}};
}

std::vector<std::string> dtfe_fields(const std::vector<std::string>& fields) {
    std::vector<std::string> out;
    for (const auto& f : kDtfeAllowedFields)
        if (contains(fields, f)) out.push_back(f);
    return out;
}

std::string num(double v) { return v == std::floor(v) && std::isfinite(v) ? std::to_string(int64_t(v)) : py_float_repr(v); }

std::string snaps_text(const std::vector<int64_t>& snaps_in) {
    std::set<int64_t> u(snaps_in.begin(), snaps_in.end());
    std::vector<int64_t> s(u.begin(), u.end());
    std::string out;
    for (size_t k = 0; k < s.size() && k < 8; k++) out += (k ? " " : "") + snap3(s[k]);
    if (s.size() > 8) out += " (+" + std::to_string(s.size() - 8) + ")";
    return out;
}

std::string detail::snapshots_text(const std::vector<int64_t>& snaps) {
    return std::string(std::set<int64_t>(snaps.begin(), snaps.end()).size() == 1 ? "snapshot " : "snapshots ") + snaps_text(snaps);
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
    const std::string py = python_place(false);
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

bool Step::splits_log() const {
    const std::string name = argv.empty() ? "" : argv[0].substr(argv[0].rfind('/') + 1);
    return !tee.empty() && (name.rfind("DTFE", 0) == 0 || name.rfind("PS-DTFE", 0) == 0);
}

// the step with its output into 'log' too
static std::string piped(const Step& st, const std::string& log) {
    if (!st.splits_log()) return shell(st.argv, st.env) + " 2>&1 | tee " + q(log);
    return "LAMINA_SPLIT_LOG=1 " + shell(st.argv, st.env) + " 2>&1 | " + shell({places().repo + "/lamina", "split-log", log}, {});
}

std::string Step::line() const { return tee.empty() ? shell(argv, env) : piped(*this, tee); }

json::object Step::to_json() const {
    return {{"label", label}, {"argv", str_array(argv)}, {"env", env.to_json()}, {"tee", tee}, {"after", after},
            {"line", line()}};
}

std::string script_text(const std::vector<Step>& steps) {
    std::string out;
    for (size_t k = 0; k < steps.size(); k++)               // (a step that waits for the one before it: only where that one succeeds)
        out += (k ? !steps[k].after.empty() && steps[k].after == steps[k - 1].label ? " &&\n" : "\n" : "") + steps[k].line();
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
// 'mark': what a failure sets too (Step::after of a later step)
std::string export_line(const Step& st, const std::string& mark) {
    if (st.tee.empty()) return st.line() + (mark.empty() ? " || failed=$((failed + 1))" : " || { failed=$((failed + 1)); " + mark + "; }");
    const std::string log = q(st.tee), part = q(st.tee + ".partial"), failed = q(st.tee + ".failed");
    return "if " + piped(st, st.tee + ".partial") + "; then\n    mv -f " + part + " " + log +
           " && rm -f " + failed + "\nelse\n    mv -f " + part + " " + failed + "; failed=$((failed + 1))" + (mark.empty() ? "" : "; " + mark) + "\nfi";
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
            {"job-name", get("job_name").empty() ? "lamina" : get("job_name")}, {"time", get("time")},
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
        lines.push_back("if type module >/dev/null 2>&1 && [ -f scripts/cluster/env.sh ]; then . scripts/cluster/env.sh || exit 1; fi");
        lines.push_back("./lamina resources");
    } else {
        lines.push_back(image ? "# (on another computer: fix the data paths first)" : "# (on another computer: fix REPO and the data paths first)");
        lines.push_back(image ? elsewhere : "REPO=" + q(places().repo));
        lines.push_back("cd \"$REPO\" || exit 1");
    }
    lines.push_back("set -o pipefail");
    lines.push_back("failed=0");
    // (as the app runs them: a step whose Step::after failed is left out, and counts as failed)
    std::map<std::string, std::string> marks;
    for (const auto& st : steps)
        if (!st.after.empty()) marks.emplace(st.after, "failed_" + std::to_string(marks.size() + 1));
    for (const auto& st : steps) {
        const auto own = marks.find(st.label);
        const std::string mark = own == marks.end() ? "" : own->second + "=1";
        const bool waits = std::any_of(steps.begin(), steps.end(), [&](const Step& s) { return !st.after.empty() && s.label == st.after; });
        lines.push_back("# " + st.label);
        if (waits) {
            lines.push_back("if [ -n \"${" + marks.at(st.after) + ":-}\" ]; then");
            lines.push_back("    echo " + q("skipped: " + st.label + ": '" + st.after + "' failed") + " >&2; failed=$((failed + 1))" +
                            (mark.empty() ? "" : "; " + mark));
            lines.push_back("else");
        }
        lines.push_back(export_line(st, mark));
        if (waits) lines.push_back("fi");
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
            if (k == "slower") {
                rec[k] = v;
            } else if (k == "partition" || k == "mc" || k == "over_budget") {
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

std::string slower_text(const json::object& rec) {
    static const std::map<std::string, std::string> names = {
        {"cusps", "cusps"}, {"per-stream", "per-stream values"}, {"halo-release", "halo release"},
        {"velocity-std", "velocity standard deviation"}, {"scalar", "per-particle value"},
        {"cell-centre-values", "values at the cell centres"},
        {"tessellation-cache", "tessellation folder"}, {"double", "double precision"}, {"per-tet-gradient", "velocity derivatives per tetrahedron"}};
    const json::value* v = rec.if_contains("slower");
    std::string out;
    for (const auto& w : words(v && v->is_string() ? std::string(v->as_string()) : std::string())) {
        const auto it = names.find(w);
        out += (out.empty() ? "" : ", ") + (it != names.end() ? it->second : w);
    }
    return out;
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
        if (ec || !d.is_object()) throw std::runtime_error("");
        const auto& o = d.as_object();
        const json::value* m = o.if_contains("method");
        st.method = m ? machine::py_str(*m) : "point";
        if (const json::value* fs = o.if_contains("fields")) {
            if (!fs->is_array()) throw std::runtime_error("");
            for (const auto& x : fs->as_array()) st.fields.push_back(machine::py_str(x));
        }
        auto geti = [&](const char* k) {
            const json::value* v = o.if_contains(k);
            if (!v) return int64_t(0);
            const auto i = runlog::py_int(*v);
            if (!i) throw std::runtime_error("");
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
    } catch (const std::exception&) {
        StackState bad;
        bad.readable = false;
        return bad;
    }
}

bool stack_process(const std::string& args) {
    const std::string s = ascii::lower(args);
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
    if (!one_of(kOutputs, output_)) output_ = "grids";
    if (stack_method != "exact" && stack_method != "point") stack_method = "exact";
    std::vector<std::string> known;
    for (const auto& f : kStackFields)
        if (contains(stack_fields, f.name)) known.push_back(f.name);
    stack_fields = known;
    advanced = advanced_object(clean_advanced(advanced, advanced_keys()));
    prefix_of_quality(output_prefix, *this);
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
    boolean("plan_only", s.plan_only);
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
    if (!tess_folder.empty()) d["tess_folder"] = tess_folder;
    d["keep_tess"] = keep_tess;
    if (!brick_grids) d["brick_grids"] = false;   // (written only when off)
    if (!mean_field_grids) d["mean_field_grids"] = false;
    if (!mean_field_extra.empty()) d["mean_field_extra"] = mean_field_extra;   // (written only when set)
    if (!tng_fields.empty()) d["tng_fields"] = tng_fields;                     // (written only when set)
    if (!tables.empty()) d["tables"] = tables;                                 // (written only when set)
    if (!stream_twins.empty()) d["stream_twins"] = stream_twins;               // (written only when set)
    if (!density_weighted.empty()) d["density_weighted"] = density_weighted;   // (written only when set)
    d["start_over"] = start_over;
    if (plan_only) d["plan_only"] = true;                                      // (written only when set)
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
    if (!s.keep_tess) d.erase("keep_tess");          // (a run in partitions writes the tessellation it keeps itself)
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
    return memory_key_of(*this, {"snapshots", "tess_cache", "tess_folder", "brick_grids", "mean_field_grids", "mean_field_extra", "tng_fields", "tables", "start_over",
                                 "plan_only"});
}

std::vector<std::string> JobSpec::run_fields() const {
    if (smooth()) return fields;                                               // (the rest: 'lamina meanfield', after the run)
    const bool ps = estimator() == "ps";
    std::vector<std::string> out = ps ? fields : dtfe_fields(fields);
    const auto add = [&](const std::string& ticked, std::initializer_list<std::pair<const char*, const char*>> named) {
        const auto w = words(ticked);
        for (const auto& [option, field] : named)
            if ((contains(w, option) || contains(w, "all")) && !contains(out, field)) out.push_back(field);   // (once)
    };
    add(mean_field_extra, {{"momentum", "momentum_a"}, {"density_gradient", "densityGradient_a"}});
    if (ps) add(density_weighted, {{"velocity", "velocityRho_a"}, {"divergence", "divergenceRho_a"}, {"shear", "shearRho_a"},
                                   {"vorticity", "vorticityRho_a"}});
    return out;
}

Problems RunSpec::problems() const {
    Problems out = sim_problems(data_root, sim);
    if (!out.empty()) return out;
    if (snapshots.empty()) out.emplace_back("hint", "Tick the snapshots to run");
    if (grid < 8 || grid > 4096)
        out.emplace_back("error", "Grid " + std::to_string(grid) + kCube + ": choose 8 to 4096");
    auto add = [&](const Problems& p) { out.insert(out.end(), p.begin(), p.end()); };
    const auto add_positions = [&] {
        if (estimator_ == "ps") add(initial_position_problems(sim_path(), snapshots));
    };
    if (is_stack()) {
        add(stack_problems());
        add_positions();
        return out;
    }
    add(binary_problems(estimator_, job_precision(*this)));
    add_positions();
    add(scratch_problems(scratch_dir));
    add(run_option_problems(*this));
    add(advanced_problems(*this));
    if (estimator_ == "dtfe") {
        if (dtfe_fields(fields).empty())
            out.emplace_back("error", "Tick a field that standard DTFE has (dispersion needs PS-DTFE)");
    }
    add(smooth_problems(*this, !slice_plane.empty()));
    if (estimator_ == "ps") {
        add(ps_option_problems(*this));
        if (!slice_plane.empty() && !is_file(slice_plane))
            out.emplace_back("error", "Hi-res slice not found: " + slice_plane);
        bool bad = py_strip(output_prefix).empty();
        for (char c : output_prefix) bad = bad || c == '/' || py_space(c);
        if (bad) out.emplace_back("error", "The output prefix must be one word, without /");
    } else if (!slice_plane.empty() && !is_file(slice_plane)) {
        out.emplace_back("error", "Hi-res slice not found: " + slice_plane);
    }
    add(tng_problems(*this, sim_path(), snapshots));
    add(fates_problems(*this, sim_path(), snapshots, estimator_ == "ps" ? output_prefix : "output"));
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
    env.update(smooth_env(*this));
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
    return Step{sim + ": memory check", argv, env, "", ""};
}

std::vector<Step> RunSpec::steps() const {
    if (is_stack()) return stack_steps();
    auto [argv, env] = command();
    if (plan_only) env.set("DRY_RUN", "1");
    return {Step{sim + ": grids, " + snapshots_text(snapshots), argv, env, "", ""}};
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
std::string stack_label(const std::string& n) {
    for (const auto& f : kStackFields)
        if (n == f.name) return f.label;
    return n;
}
std::string stack_file(const std::string& n) {
    static const std::map<std::string, std::string> m = {
        {"density", "density.f32"},   {"streams", "streams.u16"},     {"caustic", "caustic.u8"},
        {"velocity", "velocity.f32"}, {"dispTrace", "dispTrace.f32"}, {"velDiv", "velDiv.f32"}};
    return m.at(n);
}
double stack_budget_gb(const RunSpec& s) {           // the Advanced row's, else what 'lamina stack' reads (0: none)
    const double budget = job_memory_budget(s);
    return budget > 0 ? budget : ::Env::real("LAMINA_MEM_BUDGET_GB", 0.0);
}
// of the first snapshot chosen that is here, else of the simulation (0: unknown)
double run_particles(const RunSpec& s) {
    for (const auto n : s.snapshots)
        if (const auto c = snapshot_particles(join(join(s.sim_path(), "snapdir_" + snap3(n)), "combined_" + snap3(n) + ".hdf5"))) return double(*c);
    return double(dm_particles(s.sim).value_or(0));
}
double disk_free(const std::string& p) {
    struct statvfs st;
    if (::statvfs(p.c_str(), &st) != 0) return -1;
    return disk_free_bytes(p);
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
    if (m.gpu && *m.gpu) return false;
    for (const auto& n : stack_fields)
        if (n != "density" && n != "streams" && n != "caustic") return false;
    return ::Env::tristate("LAMINA_STACK_SWEEP") != 0 &&
           stack_sweep_fits(run_particles(*this), double(grid) * double(grid), stack_budget_gb(*this));
}

double stack_sweep_room(double budget_gb) {
    return budget_gb > 0 ? budget_gb * gb::kMemory : kSweepMemoryShare * physical_memory_bytes();
}
bool stack_sweep_fits(double particles, double pixels, double budget_gb) {
    return kSweepParticleBytes * particles + 32 * 18.0 * pixels <= stack_sweep_room(budget_gb);
}

int64_t stack_cell_bytes(const std::vector<std::string>& fields) {
    // measured on 17 Dec 2026 from the peak RSS of CPU runs of 8 and 24 slices with '--ps-no-diagnostics' (the window
    // cropped per partition, 3 partitions in flight): the density with the stream counts, then what each field adds
    static const std::map<std::string, int> bytes = {{"density", 24},  {"streams", 0},     {"caustic", 6},
                                                     {"velocity", 46}, {"dispTrace", 115}, {"velDiv", 262}};
    int64_t b = bytes.at("density");
    for (const auto& n : fields)
        if (n != "density" && bytes.count(n)) b += bytes.at(n);
    return b;
}

int64_t stack_slices_per_run(const std::vector<std::string>& fields, int64_t nu, int64_t nv, double budget_gb) {
    // (25% more than measured, and the stack tool's own slices while the next run computes: the velocity's 12 bytes, else 4)
    const double per_slice = double(nu * nv) * (double(stack_cell_bytes(fields)) * 1.25 + (contains(fields, "velocity") ? 12 : 4));
    return std::clamp<int64_t>(int64_t(stack_window_room(budget_gb) / per_slice), 1, kStackMaxSlicesPerRun);
}

double stack_window_room(double budget_gb) {
    double room = kStackMemoryShare * physical_memory_bytes();
    if (const double avail = available_memory_bytes(); avail > 0) room = std::min(room, kStackAvailableShare * avail);
    return budget_gb > 0 ? std::min(room, budget_gb * gb::kMemory) : room;
}

double RunSpec::stack_room() const {
    if (!stack_sweeps()) return stack_window_room(0);
    const double avail = available_memory_bytes();
    return avail > 0 ? std::min(stack_sweep_room(0), kSweepAvailableShare * avail) : stack_sweep_room(0);
}

int64_t RunSpec::stack_slices_per_run() const {
    return std::min(grid, jobs::stack_slices_per_run(stack_fields, grid, grid, stack_budget_gb(*this)));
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
        } else if (!st->readable) {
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
    if (st && st->readable &&
        std::set<std::string>(st->fields.begin(), st->fields.end()) ==
            std::set<std::string>(stack_fields.begin(), stack_fields.end()))
        return st->fields;
    return stack_fields;
}

std::pair<std::vector<std::string>, Env> RunSpec::stack_command(int64_t snap) const {
    const QualityMode m = mode();
    const bool exact = stack_method == "exact";
    const std::string& cache = tess_cache.empty() ? tess_folder : tess_cache;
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
        if (!cache.empty()) argv.insert(argv.end(), {"--cache", expanded(cache)});
        return {argv, env};
    }
    if (m.gpu && *m.gpu) {                       // the Advanced Device: the GPU, alone or with the CPU
        argv.push_back("--gpu-share");
        argv.push_back(m.gpu_share == "1" ? "1" : "0.4");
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
    if (!cache.empty()) argv.insert(argv.end(), {"--cache", expanded(cache)});
    return {argv, env};
}

std::vector<Step> RunSpec::stack_steps() const {
    std::vector<Step> out;
    std::set<int64_t> u(snapshots.begin(), snapshots.end());
    for (const auto n : u) {
        const auto [argv, env] = stack_command(n);
        const std::string label = sim + (stack_method == "exact" ? ": slice stack, " : ": slice stack of point values, ") + snapshots_text({n});
        out.push_back(Step{label, argv, env, "", ""});
        if (stack_columns)
            out.push_back(Step{sim + ": column copy, " + snapshots_text({n}), {places().repo + "/lamina", "columns", stack_dir(n)},
                               Env(), "", label});
    }
    return out;
}

Problems RunSpec::stack_problems() const {
    Problems out = run_option_problems(*this);
    const auto ap = advanced_problems(*this);
    out.insert(out.end(), ap.begin(), ap.end());
    if (estimator_ != "ps") out.emplace_back("error", "Slice stacks need PS-DTFE");
    if (quality == "smooth") out.emplace_back("error", "Slice stacks take no Smooth: choose Exact");
    if (quality == "fast" && stack_method == "exact")
        out.emplace_back("error", "Exact cell averages need Exact: choose it, or Point values");
    if (stack_fields.empty()) out.emplace_back("error", "Tick at least one stack field");
    if (!binary_built("ps")) out.emplace_back("error", not_built("ps"));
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
        out.emplace_back("error", missing.size() > 1 ? "Snapshots " + snaps_text(missing) + " are not merged: merge them on the Data tab"
                                                     : "Snapshot " + snaps_text(missing) + " is not merged: merge it on the Data tab");
    const auto plan = stack_plan();
    const auto writers = stack_writers();
    for (const auto& r : plan) {
        const std::string at = "Snapshot " + snap3(r.snap) + ": ", folder = name_of(r.dir);
        std::optional<int64_t> busy;
        for (const auto& [pid, args] : writers)
            if (!busy && writes_stack(args, sim, r.snap, grid, r.dir, stack_method)) busy = pid;
        if (busy) {
            out.emplace_back("error", at + "another run is writing this stack (pid " + std::to_string(*busy) + "). Wait, or stop it.");
            continue;
        }
        const auto& st = r.state;
        if (r.status == "unreadable") {
            out.emplace_back("error", at + folder + " cannot be read. Move it away.");
        } else if (r.status == "other") {
            const bool same = st->method == stack_method && st->slices == grid && st->nu == grid && st->nv == grid;
            std::string fl;
            for (const auto& f : st->fields) fl += (fl.empty() ? "" : ", ") + stack_label(f);
            out.emplace_back("error", at + folder + (same ? " holds " + fl + ". Tick those, or move it away." : " holds another stack. Move it away."));
        } else if (r.status == "continue") {
            out.emplace_back("info", at + "continues at slice " + std::to_string(st->written + 1) + " of " + std::to_string(st->slices));
        } else if (r.status == "complete") {
            out.emplace_back("info", at + "complete" + (r.columns ? ", only its column copy is left" : ""));
        }
    }
    int64_t need = 0;
    for (const auto& r : plan) need += r.left + r.columns;
    if (need) {
        const double free = disk_free(sim_path());
        const double margin = (2.0 + 5.0 * stack_columns) * 1e9;
        if (free >= 0 && double(need) + margin > free)
            out.emplace_back("error", "Not enough disk: ~" + gb::disk(double(need) + margin) + " needed, " + gb::disk(free) + " free");
        else if (free >= 0 && double(need) + margin + double(stack_run_bytes()) > free)
            out.emplace_back("warning", "The disk will be nearly full: ~" + gb::disk(double(need) + margin + double(stack_run_bytes())) +
                                            " needed, " + gb::disk(free) + " free");
    }
    return with_busy();
}

std::optional<times::Expected> RunSpec::stack_time(const std::vector<StackRow>& plan) const {
    times::Expected all;
    const auto add = [&](times::Timing want, const char* kind, int64_t slices) {
        want.kind = kind, want.what = sim, want.cells = double(slices) * double(grid) * double(grid), want.fields = stack_fields;
        const auto t = times::expect(want);
        if (t) all.seconds += t->seconds;
        all.rough = all.rough || !t || t->rough;
        return t.has_value();
    };
    times::Timing stack;
    stack.like = times::stack_route(stack_method == "exact", stack_sweeps(), mode().gpu.value_or(false), run_mode);
    stack.particles = double(dm_particles(sim).value_or(0));
    for (const auto& r : plan) {
        if (r.status != "new" && r.status != "continue") {
            if (r.columns) add({}, "column copy", grid);
            continue;
        }
        if (!(stack.particles > 0)) stack.particles = particles_in(join(sim_path(), "snapdir_" + snap3(r.snap) + "/combined_" + snap3(r.snap) + ".hdf5"));
        if (!add(stack, "stack", r.state ? r.state->slices - r.state->written : grid)) return std::nullopt;
        if (r.columns) add({}, "column copy", grid);
    }
    return all.seconds > 0 ? std::optional<times::Expected>(all) : std::nullopt;
}

std::string RunSpec::stack_estimate() const {
    std::vector<StackRow> plan;
    if (!sim.empty() && root_ok(data_root) && is_dir(sim_path())) plan = stack_plan();
    const size_t n = std::set<int64_t>(snapshots.begin(), snapshots.end()).size();
    std::string text = "\xE2\x89\x88 " + gb::disk(double(stack_bytes()) * (stack_columns ? 2 : 1)) + " per snapshot";
    const std::string sep = "   \xC2\xB7   ";
    if (!plan.empty()) {
        if (const auto t = stack_time(plan)) text += sep + times::about(*t, "\xE2\x89\x88 ");
        int64_t need = 0;
        for (const auto& r : plan) need += r.left + r.columns;
        const double free = disk_free(sim_path());
        const std::string free_text = free >= 0 ? ", " + gb::disk(free) + " free" : "";
        text += need ? sep + gb::disk(double(need)) + " to write" + free_text : sep + "complete";
        if (n == 1) text += sep + "snapdir_" + snap3(plan[0].snap) + "/" + name_of(plan[0].dir);
    }
    return text + sep + std::to_string(n) + " snapshot" + (n != 1 ? "s" : "");
}

std::string RunSpec::summary() const {
    const std::string mode_text = run_mode == "balanced" ? "" : ", " + run_mode;
    std::string quality_text = ", " + quality_name(one_of(kQualities, quality) ? quality : kQualityDefault);
    const std::string est = estimator_ == "ps" ? "PS-DTFE" : "standard DTFE";
    const std::string sep = " \xC2\xB7 ";
    return "Grids" + sep + sim + sep + snaps_text(snapshots) + sep + est + (is_stack() ? " slice stack" : "") + " " +
           std::to_string(grid) + kCube + quality_text + mode_text + (plan_only && !is_stack() ? sep + "dry run" : "");
}

}  // namespace lamina::jobs
