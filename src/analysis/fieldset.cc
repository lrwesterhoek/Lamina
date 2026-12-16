#include "fieldset.h"
#include "../env_knobs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>

#include <hdf5.h>

namespace fs = std::filesystem;

namespace lamina {

namespace {

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }

constexpr double kDefaultLambdaTh = 0.3;          // io.DEFAULT_LAMBDA_TH

const std::vector<std::string> kNoAvgVariant{"caustic", "caustic_class", "tet_touch"};
const std::map<std::string, std::string> kMeanFieldFiles{{"divergence", "DivMean"}, {"shear", "ShearMean"}};
const std::vector<std::string> kCoarseMode{"tweb", "velVweb"};
const std::vector<std::string> kCoarseOr{"hidden_streams", "caustic", "causticClass"};
const std::vector<std::string> kCoarseMass{"velDisp", "velDispTensor"};

bool contains(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

std::string name_of(const std::string& p) { return fs::path(p).filename().string(); }

}  // namespace

const std::vector<FieldInfo>& fields_table() {
    static const std::vector<FieldInfo> t{
        {"density", "den", 1, false},
        {"velocity", "vel", 3, false},
        {"streams", "streams", 1, true},
        {"hidden_streams", "hidden_streams", 1, true},
        {"caustic", "caustic", 1, true},
        {"caustic_class", "causticClass", 1, true},
        {"tet_touch", "tetTouch", 1, true},
        {"dispersion", "velDisp", 1, true},
        {"dispersion_tensor", "velDispTensor", 6, true},
        {"divergence", "velDiv", 1, false},
        {"shear", "velShear", 5, false},
        {"vorticity", "velVort", 3, false},
        {"gradient", "velGrad", 9, false},
        {"tweb", "tweb", 1, false},
        {"tweb_eigenvalues", "twebEig", 3, false},
        {"vweb", "velVweb", 1, false},
        {"vweb_eigenvalues", "velVwebEig", 3, false},
        {"divergence_streams", "velDivStreams", 1, true},
        {"gradient_streams", "velGradStreams", 9, true},
        {"shear_streams", "velShearStreams", 5, true},
        {"vorticity_streams", "velVortStreams", 3, true},
        {"mass_flux_divergence", "massFluxDiv", 1, true},
    };
    return t;
}

const FieldInfo* field_info(const std::string& name) {
    for (const auto& f : fields_table())
        if (f.name == name) return &f;
    return nullptr;
}

std::optional<double> velocity_scale_exp(const std::string& name) {
    static const std::map<std::string, double> e{
        {"velocity", 0.5}, {"divergence", 0.5}, {"shear", 0.5}, {"vorticity", 0.5}, {"gradient", 0.5},
        {"divergence_streams", 0.5}, {"gradient_streams", 0.5}, {"shear_streams", 0.5}, {"vorticity_streams", 0.5},
        {"mass_flux_divergence", 0.5}, {"dispersion", 1.0}, {"dispersion_tensor", 1.0}};
    auto it = e.find(name);
    if (it == e.end()) return std::nullopt;
    return it->second;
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

// ------------------------------------------------------------------ mean-field grids
std::map<std::string, std::string> mean_field_paths(const std::string& velocity) {
    std::map<std::string, std::string> out;
    for (const auto& [nm, sfx] : kMeanFieldFiles) out[nm] = velocity + sfx;
    return out;
}

std::string mean_field_stamp_path(const std::string& velocity) {
    const fs::path v(velocity);
    return (v.parent_path() / (v.stem().string() + ".meanfield.json")).string();
}

void write_mean_field_stamp(const std::string& velocity, double box_mpc, const std::vector<std::string>& names) {
    const FileStamp st = file_stamp(velocity);
    json::object o;
    o["velocity"] = name_of(velocity);
    o["size"] = st.size;
    o["mtime_ns"] = st.mtime_ns;
    o["box_mpc"] = double(box_mpc);
    json::object f;
    const auto paths = mean_field_paths(velocity);
    for (const auto& nm : names) f[nm] = name_of(paths.at(nm));
    o["fields"] = f;
    write_text_atomic(mean_field_stamp_path(velocity), py_json_dumps(o, 1) + "\n");
}

std::map<std::string, std::string> mean_field_files(const std::string& velocity, double box_mpc) {
    std::map<std::string, std::string> out;
    try {
        auto s = read_json_file(mean_field_stamp_path(velocity));
        if (!s || !s->is_object()) return out;
        const auto& o = s->as_object();
        const FileStamp st = file_stamp(velocity);
        if (!st.ok() || json_str(o.at("velocity")) != name_of(velocity) || json_int(o.at("size")) != st.size ||
            json_int(o.at("mtime_ns")) != st.mtime_ns ||
            std::fabs(json_num(o.at("box_mpc")) - box_mpc) > 1e-9 * std::fabs(box_mpc))
            return out;
        const auto want = mean_field_paths(velocity);
        for (const auto& kv : o.at("fields").as_object()) {
            const std::string nm(kv.key());
            auto it = want.find(nm);
            if (it != want.end() && kv.value().is_string() && json_str(kv.value()) == name_of(it->second) &&
                fs::is_regular_file(it->second))
                out[nm] = it->second;
        }
    } catch (const std::exception&) {
        out.clear();
    }
    return out;
}

// ------------------------------------------------------------------ coarse copies
std::string coarse_mode(const std::string& suffix) {
    const std::string s = starts_with(suffix, "a_") ? suffix.substr(2) : suffix;
    return contains(kCoarseMode, s) ? "mode" : contains(kCoarseOr, s) ? "or" : contains(kCoarseMass, s) ? "mass" : "mean";
}

std::string copy_mode(const std::string& root, const std::string& sfx) {
    const std::string m = coarse_mode(sfx);
    const std::string pass = starts_with(sfx, "a_") ? "a_" : "";
    if (sfx == pass + "vel")                // the velocity: the block's momentum over its mass, with the density beside
        return fs::is_regular_file(root + "." + pass + "den") ? "mass-vel" : "mean";
    if (m != "mass") return m;
    if (!fs::is_regular_file(root + "." + pass + "den")) return "mean";
    return fs::is_regular_file(root + "." + pass + "vel") ? "mass" : "mass-den";
}

namespace {
// the rule a stamp says a copy took (one written before the rules were recorded: the rules of then)
std::string stamped_mode(const std::string& sfx, const json::object& rec) {
    if (rec.contains("mode")) return json_str(rec.at("mode"));
    const std::string s = starts_with(sfx, "a_") ? sfx.substr(2) : sfx;
    return contains(kCoarseMode, s) ? "ngp" : contains(kCoarseOr, s) ? "or" : "mean";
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
    return (fs::path(root).parent_path() / ("coarse" + std::to_string(level))).string();
}

std::string coarse_stamp_path(const std::string& root, int level) {
    return (fs::path(coarse_dir(root, level)) / (name_of(root) + ".coarse.json")).string();
}

std::map<std::string, std::string> coarse_files(const std::string& root, int level) {
    std::map<std::string, std::string> out;
    try {
        auto s = read_json_file(coarse_stamp_path(root, level));
        if (!s || !s->is_object()) return out;
        const auto& o = s->as_object();
        if (int(json_num(o.at("level"))) != level || json_str(o.at("prefix")) != name_of(root)) return out;
        const int64_t n = json_int(o.at("n")), item = json_int(o.at("itemsize"));
        for (const auto& kv : o.at("files").as_object()) {
            const std::string sfx(kv.key());
            const std::string full = root + "." + sfx;
            const std::string copy = (fs::path(coarse_dir(root, level)) / (name_of(root) + "." + sfx)).string();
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

// io.run_lambda_th: the last '--lambda-th X' in the run log, else the binary's '(lambda_th = X)', else 0.3
double run_lambda_th(const std::string& runlog) {
    const std::string text = read_text(runlog);
    if (text.empty()) return kDefaultLambdaTh;
    for (const char* pat : {R"(--lambda-th[ =]+([-+0-9.eE]+))", R"(lambda_th = ([-+0-9.eE]+))"}) {
        const std::regex re(pat);
        std::string last;
        for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it)
            last = (*it)[1].str();
        if (last.empty()) continue;
        try {
            size_t used = 0;
            const double v = std::stod(last, &used);
            return used == last.size() ? v : kDefaultLambdaTh;     // Python's float() takes the whole word or fails
        } catch (const std::exception&) {
            return kDefaultLambdaTh;
        }
    }
    return kDefaultLambdaTh;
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
        const std::string nm = e.path().filename().string();
        if (starts_with(nm, "combined_") && ends_with(nm, ".hdf5")) found.push_back(e.path().string());
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? "" : found.front();
}

static std::string expand_user(const std::string& p) {
    if (p == "~" || starts_with(p, "~/")) {
        const char* home = std::getenv("HOME");
        if (home && *home) return std::string(home) + p.substr(1);
    }
    return p;
}

std::string require_data_root() {
    const char* env = ::Env::value("LAMINA_DATA_ROOT");
    if (env && *env) return py_path(expand_user(env));
    fail("no data root: set LAMINA_DATA_ROOT to the folder that holds the simulations");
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
                if (starts_with(c.path().filename().string(), "snapdir_")) return true;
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
            if (fs::is_directory(d, e4) && has_snapdir(d)) names.push_back(d.filename().string());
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
    m.hubble_h = need("HubbleParam")[0];
    if (!h5_attr_exists(combined, "Header", "HFreeUnits")) mass /= m.hubble_h;
    m.particle_mass = mass;
    m.redshift = need("Redshift")[0];
    m.rho_bar = double(m.n_particles) * mass / std::pow(m.box_mpc, 3.0);   // Python's box ** 3 is pow()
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
                std::cout << "[dtfelib] " << name_of(snapdir)
                          << ": both ps_output.* and output.* present; using method='ps' (pass --estimator dtfe to switch)"
                          << std::endl;
                method = "ps";
            } else if (ps) method = "ps";
            else if (dt) method = "dtfe";
            else fail("no DTFE output fields (ps_output.*/output.*) in " + snapdir);
        } else {
            method = meth;
        }
    }
    if (method != "ps" && method != "dtfe") fail("method must be 'ps', 'dtfe' or 'auto', got '" + meth + "'");
    if (pfx.empty()) prefix = method == "ps" ? "ps_output." : "output.";
    else if (!has_fields(prefix))
        fail("no field grids with prefix '" + prefix + "' in " + snapdir + " (written with run_ps_dtfe.sh OUTPUT_PREFIX=" +
             prefix.substr(0, prefix.size() - 1) + "?)");
    const std::string combined = first_combined_in(snapdir);
    if (combined.empty()) fail("no combined_*.hdf5 snapshot in " + snapdir + " (needed for units)");
    meta = read_snapshot_meta(combined);
}

bool FieldSet::has_fields(const std::string& pfx) const {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(snapdir, ec)) {
        const std::string nm = e.path().filename().string();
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
    return (fs::path(snapdir) / (prefix + avg + f->suffix)).string();
}

bool FieldSet::has(const std::string& name) const {
    try {
        return fs::is_regular_file(field_path(name));
    } catch (const std::exception&) {
        return false;
    }
}

std::string FieldSet::root() const { return (fs::path(snapdir) / prefix.substr(0, prefix.size() - 1)).string(); }

bool FieldSet::face_gradient() const {
    if (method != "ps") return false;
    if (fs::exists(field_path("divergence_streams"))) return true;
    return !averaged && run_face_gradient((fs::path(snapdir) / (prefix + "runlog")).string());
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

std::vector<double> FieldSet::load(const std::string& name, bool scaled) const {
    const std::string p = field_path(name);
    if (!fs::exists(p)) fail(p + " (field '" + name + "', method '" + method + "')");
    const int item = dtype_bytes(name);
    const int64_t n = grid_n(), count = n * n * n * field_info(name)->ncomp;
    std::vector<double> out;
    out.resize(size_t(count));
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) fail("cannot open " + p);
    const float fac = scaled ? scale_factor32(name) : 1.0f;
    const int64_t chunk = 1 << 22;
    std::vector<unsigned char> buf(size_t(chunk) * size_t(item));
    for (int64_t at = 0; at < count; at += chunk) {
        const int64_t m = std::min(chunk, count - at);
        if (std::fread(buf.data(), size_t(item), size_t(m), f) != size_t(m)) {
            std::fclose(f);
            fail(p + ": shorter than " + std::to_string(count) + " values");
        }
        if (item == 4) {
            const float* v = reinterpret_cast<const float*>(buf.data());
            for (int64_t i = 0; i < m; i++) out[size_t(at + i)] = double(fac != 1.0f ? v[i] * fac : v[i]);
        } else {
            const double* v = reinterpret_cast<const double*>(buf.data());
            for (int64_t i = 0; i < m; i++) out[size_t(at + i)] = fac != 1.0f ? v[i] * double(fac) : v[i];
        }
    }
    std::fclose(f);
    return out;
}

std::vector<double> FieldSet::density_mean() const {
    std::vector<double> raw = load("density");
    // the convention from every 997th value (FieldSet._density_convention)
    double s = 0;
    int64_t c = 0;
    for (size_t i = 0; i < raw.size(); i += 997, c++) s += raw[i];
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
            for (auto& x : raw) x = double(float(x) / rb);
        } else {
            for (auto& x : raw) x = x / meta.rho_bar;
        }
    }
    return raw;
}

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
    const std::string name = fs::path(runlog).filename().string();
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
