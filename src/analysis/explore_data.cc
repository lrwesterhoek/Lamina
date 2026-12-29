// The data side of the Explore tab (tests/reference/gui/grids.py), no Qt. See explore_data.h.
#include "explore_data.h"

#include "../posix_compat.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>

#include "../field_table.h"
#include "ascii.h"
#include "cancel.h"
#include "explore_view.h"
#include "fieldset.h"
#include "h5util.h"
#include "manifest.h"
#include "runlog.h"
#include "util.h"

namespace lamina::explore {

namespace fs = std::filesystem;

namespace {

// Every grid's name, label, unit, components and colour hints come from the field table (src/field_table.h), which
// lamina, the binaries and Python read too. The run, auxiliary and extra rows hold the names Explore shows; a mean
// row (the mean-field grids) shares its run field's name and is shown through the gradient family.
const fieldtable::Row* table_row(const std::string& name) {
    for (const auto& r : fieldtable::kRows)
        if (r.group != fieldtable::kMean && name == r.name) return &r;
    return nullptr;
}
// the field menu's order (tests/reference/gui/grids.py FIELD_LABELS), each label the table's
constexpr const char* kMenu[] = {
    "density", "streams", "hidden_streams", "cell_streams", "cell_streams_major", "stream1_density", "stream2_density",
    "stream1_share", "annihilation", "annihilation_same", "velocity", "divergence", "vorticity", "shear", "gradient",
    "divergence_streams", "vorticity_streams", "shear_streams", "gradient_streams", "mass_flux_divergence",
    "velocity_rho", "divergence_rho", "vorticity_rho", "shear_rho",
    "dispersion", "dispersion_tensor", "caustic", "caustic_class", "fold_class", "nexus_class", "tng_potential", "tng_dispersion",
    "gas_density", "gas_temperature", "gas_metallicity", "gas_magnetic", "tet_touch", "scalar", "scalar_gradient",
    "velocity_std", "qcriterion", "helicity", "velocity_curl_free", "velocity_rotational", "velocity_linear",
    "momentum", "potential", "acceleration", "tidal", "density_gradient"};
constexpr bool menu_in_table() {
    for (const char* nm : kMenu)
        if (fieldtable::comps(nm, fieldtable::kGrid, 3) < 0 && fieldtable::comps(nm, fieldtable::kAux, 3) < 0 &&
            fieldtable::comps(nm, fieldtable::kExtra, 3) < 0)
            return false;
    return true;
}
static_assert(menu_in_table(), "Explore's field menu names a field src/field_table.h does not hold");
const std::vector<std::pair<std::string, std::string>> kLabels = [] {
    std::vector<std::pair<std::string, std::string>> v;
    for (const char* nm : kMenu) v.emplace_back(nm, table_row(nm)->label);
    return v;
}();
// what a field's name leaves open: the tips of the Field menu
const std::map<std::string, std::string> kHelp = {
    {"streams", "1 = single stream; 3, 5, … in folds"},
    {"hidden_streams", "1 = folds the stream count misses; 2 = mass of an unsampled tetrahedron; 3 = both"},
    {"cell_streams", "Small fragments count too"},
    {"stream1_density", "Its mass in the cell over the volume it covers"},
    {"stream2_density", "Its mass in the cell over the volume it covers; 0 = none"},
    {"caustic_class", "Walls, filaments and nodes by the axes collapsed"},
    {"scalar", "PS-DTFE: weighted by volume; TNG fields in physical units"},
    {"velocity_rho", "Streams weighted by density; 'velocity' weights them equally"},
    {"mass_flux_divergence", "∇·(ρv/ρ̄), summed over the streams"},
    {"qcriterion", "Positive: rotation beats strain"},
    {"velocity_rotational", "Includes the box mean"},
    {"velocity_linear", "−aHf∇∇⁻²δ"},
    {"potential", "∇²φ = 3/2 Ωₘ H₀² δ / a"},
    {"tidal", "∂ᵢ∂ⱼ∇⁻²δ; its trace is δ"},
    {"annihilation", "Mean of (ρ/ρ̄)², pairs of streams included"},
    {"annihilation_same", "The part of each stream with itself"},
    {"fold_class", "Along how many axes the matter has crossed other matter"},
    {"nexus_class", "By the shape of the density, over several smoothing lengths"},
    {"tng_potential", "Of all the matter in TNG's run; its mean over the box is 0"},
    {"tng_dispersion", "Squared; of the 64 dark matter particles nearest to each"},
    {"gas_density", "Over the mean density of the gas"},
    {"gas_temperature", "By mass; star-forming gas counts as 10⁴ K"},
    {"gas_metallicity", "By mass; 1 = the Sun's, 0.0127"},
    {"gas_magnetic", "Root mean square of the physical field"},
};
const std::map<std::string, std::string> kUnits = [] {
    std::map<std::string, std::string> m;
    for (const auto& r : fieldtable::kRows)
        if (r.group != fieldtable::kMean && *r.unit) m.emplace(r.name, r.unit);
    return m;
}();

const std::map<std::string, std::string> kScalarUnits = {
    {"Potential", "(km/s)²"}, {"SubfindVelDisp", "km/s"}, {"SubfindHsml", "kpc"},
    {"SubfindDensity", "10¹⁰ M☉/kpc³"}, {"SubfindDMDensity", "10¹⁰ M☉/kpc³"}};
const std::map<std::string, std::string> kScalarNames = {{"Potential", "Gravitational potential"}};
const std::set<std::string> kSignedScalars = {"Potential"};
const std::set<std::string> kLogScalars = {"SubfindDensity", "SubfindDMDensity"};
const std::map<std::string, int> kNcomp2d = [] {     // the table's components in 2D
    std::map<std::string, int> m;
    for (const auto& r : fieldtable::kRows)
        if (r.group != fieldtable::kMean) m.emplace(r.name, r.ncomp2d);
    return m;
}();
const std::map<std::string, std::vector<std::string>> kComponents2d = {
    {"velocity", {"norm", "x", "y"}},
    {"gradient", {"trace (divergence)", "xx", "xy", "yx", "yy"}},
    {"dispersion_tensor", {"xx", "xy", "yy"}},
    {"shear", {"magnitude", "xx", "xy"}},
    {"shear_streams", {"magnitude", "xx", "xy"}},
    {"shear_rho", {"magnitude", "xx", "xy"}},
    {"velocity_rho", {"norm", "x", "y"}},
    {"scalar_gradient", {"norm", "x", "y"}},
    {"gradient_streams", {"trace (divergence)", "xx", "xy", "yx", "yy"}}};
const std::map<int, std::vector<std::string>> kComponents = {
    {3, {"norm", "x", "y", "z"}},
    {5, {"magnitude", "xx", "xy", "xz", "yy", "yz"}},
    {6, {"xx", "xy", "xz", "yy", "yz", "zz"}},
    {9, {"trace (divergence)", "xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"}}};
const std::set<std::string> kGradient = {"gradient", "divergence", "shear", "vorticity"};
const std::set<std::string> kCurl = {"vorticity", "vorticity_streams", "vorticity_rho"};
std::set<std::string> table_names(bool fieldtable::Row::*hint) {
    std::set<std::string> out;
    for (const auto& r : fieldtable::kRows)
        if (r.group != fieldtable::kMean && r.*hint) out.insert(r.name);
    return out;
}
const std::set<std::string> kLogDefault = table_names(&fieldtable::Row::log);
const std::set<std::string> kDiverging = table_names(&fieldtable::Row::diverging);
const char* const kDerived[] = {"divergence", "shear", "vorticity", "gradient"};
const std::map<std::string, std::string> kQualifier = {{"mean", "mean field ∇⟨v⟩"},
                                                       {"stream", "stream average ⟨∇v⟩"}};

// is_file, asked of the disk once in a OneLook's life
bool is_file_once(const std::string& p) {
    return OneLook::once<bool>("file|", p, [&] {
        std::error_code ec;
        return fs::is_regular_file(p, ec);
    });
}
int64_t file_size(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 ? int64_t(st.st_size) : -1;
}
// a root '<folder>/<prefix>' or a file's path in its two parts (the prefix may be empty, unlike name_of's part)
std::string prefix_of(const std::string& p) { return fs::path(p).filename().generic_string(); }
std::string parent_of(const std::string& p) { return fs::path(p).parent_path().generic_string(); }

bool truthy(const json::value* v) {
    if (!v || v->is_null()) return false;
    if (v->is_bool()) return v->as_bool();
    if (v->is_int64()) return v->as_int64() != 0;
    if (v->is_uint64()) return v->as_uint64() != 0;
    if (v->is_double()) return v->as_double() != 0.0;
    if (v->is_string()) return !v->as_string().empty();
    if (v->is_array()) return !v->as_array().empty();
    return !v->as_object().empty();
}
std::optional<double> number(const json::value* v) {
    if (!v) return std::nullopt;
    if (v->is_double()) return v->as_double();
    if (v->is_int64()) return double(v->as_int64());
    if (v->is_uint64()) return double(v->as_uint64());
    if (v->is_bool()) return v->as_bool() ? 1.0 : 0.0;
    if (v->is_string()) return runlog::py_float_text(std::string(v->as_string()));
    return std::nullopt;
}
std::optional<int> dim_of(const json::value* v) {       // a sidecar's dim when it is 2 or 3 (True == 1 is neither)
    if (!v || v->is_bool()) return std::nullopt;
    const auto d = number(v);
    if (!d || v->is_string()) return std::nullopt;
    if (*d == 2.0) return 2;
    if (*d == 3.0) return 3;
    return std::nullopt;
}

// pathlib's sort order: by path components
bool path_less(const fs::path& a, const fs::path& b) {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
                                        [](const fs::path& x, const fs::path& y) { return x.native() < y.native(); });
}

// fnmatch of one name ('*' and literal text only: the patterns here)
bool match(const std::string& pat, const std::string& s) {
    size_t p = 0, i = 0, star = std::string::npos, mark = 0;
    while (i < s.size()) {
        if (p < pat.size() && pat[p] == '*') {
            star = p++;
            mark = i;
        } else if (p < pat.size() && pat[p] == s[i]) {
            p++;
            i++;
        } else if (star != std::string::npos) {
            p = star + 1;
            i = ++mark;
        } else {
            return false;
        }
    }
    while (p < pat.size() && pat[p] == '*') p++;
    return p == pat.size();
}

// Path(base).glob('a/b/c') for patterns of plain names and '*': every part but the last names folders
std::vector<std::string> glob(const std::string& base, const std::vector<std::string>& parts) {
    std::vector<fs::path> level = {fs::path(base)};
    for (size_t k = 0; k < parts.size(); k++) {
        const bool last = k + 1 == parts.size();
        std::vector<fs::path> next;
        for (const auto& d : level) {
            std::error_code ec;
            for (fs::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
                const std::string nm = it->path().filename().generic_string();
                if (!match(parts[k], nm)) continue;
                std::error_code e2;
                if (last || fs::is_directory(it->path(), e2)) next.push_back(it->path());
            }
        }
        level = std::move(next);
    }
    std::sort(level.begin(), level.end(), path_less);
    std::vector<std::string> out;
    for (const auto& p : level) out.push_back(p.generic_string());   // ('/' on Windows too: the keys are compared)
    return out;
}

std::string stem(const std::string& name) {             // pathlib's .stem
    const auto dot = name.rfind('.');
    return dot == std::string::npos || dot == 0 ? name : name.substr(0, dot);
}

std::string read_text(const std::string& path, bool& ok) {
    std::ifstream in(path, std::ios::binary);
    ok = bool(in);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// (a file that cannot be opened now: Unread, nothing of it is remembered)
h5::Id opened(const std::string& file) {
    h5::quiet();
    try {
        return h5::open_file(file);
    } catch (const std::exception&) {
        throw Unread{};
    }
}

// A snapshot's value (h5::snapshot_value; nullopt: unreadable or absent), remembered between scans and launches: the header's
// under a tag of its own, asked first, which most files have it all in
std::optional<double> header_attr(const std::string& file, const std::string& attr) {
    const auto v = remembered_value(file, "header-first2:" + attr, [=] { return h5::header_value(opened(file), attr); });
    if (v || !h5::cosmology_name(attr)) return v;
    return remembered_value(file, "beside-header:" + attr, [=] { return h5::beside_header(opened(file), attr); });
}

std::vector<std::string> combined_files(const std::string& dir) {
    std::vector<std::string> out;
    for (const auto& f : glob(dir, {"combined_*.hdf5"})) {
        const std::string nm = name_of(f);       // combined_[0-9][0-9][0-9].hdf5
        if (nm.size() == 17 && std::isdigit((unsigned char)nm[9]) && std::isdigit((unsigned char)nm[10]) &&
            std::isdigit((unsigned char)nm[11]))
            out.push_back(f);
    }
    return out;
}

// ((lo, hi), redshift) of a TNG-layout snapshot from its combined file (h-free ckpc -> Mpc)
std::pair<std::optional<Box>, std::optional<double>> tng_box(const std::string& snapdir) {
    const auto files = combined_files(snapdir);
    if (files.empty()) return {std::nullopt, std::nullopt};
    const auto b = header_attr(files[0], "BoxSize"), z = header_attr(files[0], "Redshift");
    if (!b) return {std::nullopt, std::nullopt};
    const double box = *b / 1000.0;
    return {Box{{0.0, 0.0, 0.0}, {box, box, box}}, z ? *z : 0.0};
}

// a folder as the outputs' roots name it: absolute paths stay as given but for doubled and trailing slashes
std::string clean_path(const std::string& p) {
    return lamina_folder(fs::path(p).lexically_normal().generic_string());
}

std::optional<std::pair<int64_t, int>> grid_shape_size(int64_t size, int ncomp, int dim) {
    if (size < 0) return std::nullopt;
    for (int item : {4, 8}) {
        const double x = double(size) / item / ncomp;
        const int64_t n = int64_t(std::nearbyint(std::pow(x, 1.0 / dim)));
        int64_t cells = 1;
        for (int d = 0; d < dim; d++) cells *= n;
        if (n > 0 && cells * ncomp * item == size) return std::pair<int64_t, int>{n, item};
    }
    return std::nullopt;
}

int64_t cells_of(int64_t n, int dim) { return dim == 3 ? n * n * n : n * n; }

struct Fit {
    int hits = 0;
    int64_t n = 0;
    int bytes = 0;
};
Fit fits(const std::vector<std::pair<std::string, std::string>>& files, int dim) {
    Fit f;
    for (const auto& [name, path] : files) {
        if (auto s = grid_shape(path, ncomp_of(name, dim), dim)) {
            f.n = s->first;
            f.bytes = s->second;
            break;
        }
    }
    if (!f.n) return f;
    for (const auto& [name, path] : files)
        if (file_size(path) == cells_of(f.n, dim) * ncomp_of(name, dim) * f.bytes) f.hits++;
    return f;
}

std::vector<double> read_values(const std::string& path, int bytes, size_t count) {
    std::vector<double> out;
    std::ifstream in(path, std::ios::binary);
    if (!in) return out;
    std::vector<char> buf(count * size_t(bytes));
    in.read(buf.data(), std::streamsize(buf.size()));
    const size_t got = size_t(in.gcount()) / size_t(bytes);
    out.resize(got);
    for (size_t i = 0; i < got; i++) {
        if (bytes == 4) {
            float v;
            std::memcpy(&v, buf.data() + i * 4, 4);
            out[i] = v;
        } else {
            std::memcpy(&out[i], buf.data() + i * 8, 8);
        }
    }
    return out;
}

bool look_like_stream_counts(const std::string& path, int bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    const size_t count = 65536 / size_t(bytes);
    std::vector<char> buf(count * size_t(bytes));
    in.read(buf.data(), std::streamsize(buf.size()));
    const size_t got = size_t(in.gcount()) / size_t(bytes);
    if (got == 0) return false;
    size_t good = 0;
    for (size_t i = 0; i < got; i++) {
        if (bytes == 4) {               // in float32 throughout, as numpy compares a float32 array with 1e-3
            float v;
            std::memcpy(&v, buf.data() + i * 4, 4);
            const float w = std::nearbyint(v);
            if (std::isfinite(v) && w >= 1.0f && std::fabs(v - w) < 1e-3f) good++;
        } else {
            double v;
            std::memcpy(&v, buf.data() + i * 8, 8);
            const double w = std::nearbyint(v);
            if (std::isfinite(v) && w >= 1.0 && std::fabs(v - w) < 1e-3) good++;
        }
    }
    return double(good) / double(got) > 0.5;
}

double nanmedian_abs_diff(const std::vector<double>& x, size_t step, bool& any_finite) {
    std::vector<double> d;
    any_finite = false;
    for (size_t i = step; i < x.size(); i++) {
        const double v = std::fabs(x[i] - x[i - step]);
        if (std::isfinite(v)) any_finite = true;
        if (!std::isnan(v)) d.push_back(v);
    }
    if (!any_finite || d.empty()) return 0.0;
    const auto mid = d.begin() + std::ptrdiff_t(d.size() / 2);
    std::nth_element(d.begin(), mid, d.end());
    return d.size() % 2 ? *mid : (*std::max_element(d.begin(), mid) + *mid) / 2.0;
}

int ambiguous_dim(const std::string& root, std::pair<int64_t, int> plane, std::pair<int64_t, int> cube) {
    const std::string dir = parent_of(root), prefix = prefix_of(root);
    if (plane.second != cube.second) {
        for (const char* sfx : {"a_streams", "streams"}) {
            const std::string p = dir + "/" + prefix + "." + sfx;
            if (is_file_once(p)) {
                const bool as_plane = look_like_stream_counts(p, plane.second);
                const bool as_cube = look_like_stream_counts(p, cube.second);
                if (as_plane != as_cube) return as_plane ? 2 : 3;
                break;
            }
        }
        return 3;
    }
    std::string path;
    for (const char* sfx : {"a_den", "den"})
        if (is_file_once(dir + "/" + prefix + "." + sfx)) {
            path = dir + "/" + prefix + "." + sfx;
            break;
        }
    const int64_t n = plane.first, m = cube.first;
    if (path.empty() || n <= m) return 3;
    // (a 1024^3 density alone is one: 8 MB read and two medians, remembered between scans and launches)
    const auto dim = remembered_value(path, "plane-or-cube2:" + std::to_string(plane.second), [=]() -> std::optional<double> {
        const auto x = read_values(path, plane.second, size_t(std::min(n * n, 64 * n)));
        if (int64_t(x.size()) <= n) throw Unread{};   // (it cannot be read now: nothing is remembered)
        bool fc = false, fp = false;
        const double d_cube = nanmedian_abs_diff(x, size_t(m), fc);
        const double d_plane = nanmedian_abs_diff(x, size_t(n), fp);
        return d_plane < 0.8 * d_cube ? 2.0 : 3.0;
    }, false);
    return dim && *dim == 2.0 ? 2 : 3;
}

}  // namespace

std::optional<double> header_value(const std::string& file, const std::string& attr) { return header_attr(file, attr); }

theory::FoundCosmo cosmology(const std::string& snapshot, const std::string& beside) {
    const OneLook once;                        // (one file, asked for each value)
    const std::string& at = file_stamp(snapshot).ok() ? snapshot : beside;
    return theory::find_cosmology([&](const char* name) { return header_attr(snapshot, name); },
                                  last_answer<std::optional<theory::RunCosmology>>("run cosmology|" + at, [&] { return theory::run_cosmology(at); }, {}));
}
theory::FoundCosmo cosmology(const OutputSet& o) { return cosmology(o.snapshot_file().value_or(""), o.root); }
std::string cosmology_note(const theory::FoundCosmo& f) {
    const std::string missing = f.missing();
    return missing.empty() ? "" : "no " + missing + " in the snapshot's header: Planck 2015's";
}
bool cosmology_known(const OutputSet& o) {
    const RememberedOnly header;
    const LastAnswers run;
    (void)cosmology(o);
    return !header.missed() && !run.missed();
}

// ------------------------------------------------------------------------------------------------ tables
const std::vector<Field>& fields() {
    static const std::vector<Field> t = [] {
        std::vector<Field> v;
        for (const auto& f : fields_table()) v.push_back({f.name, f.suffix, f.ncomp, f.ps_only});
        for (const auto& r : fieldtable::kRows)     // the run's grids outside FieldSet: scalar, its gradient, velStd
            if (r.group == fieldtable::kAux) v.push_back({r.name, r.suffix, r.ncomp, r.ps_only});
        for (const auto& f : extra_fields()) v.push_back({f.name, f.suffix, f.ncomp, false});   // lamina meanfield --extra
        return v;
    }();
    return t;
}
const Field* field(const std::string& name) {
    for (const auto& f : fields())
        if (f.name == name) return &f;
    return nullptr;
}
const std::vector<std::pair<std::string, std::string>>& field_labels() { return kLabels; }
std::string field_label_base(const std::string& name) {
    for (const auto& [k, v] : kLabels)
        if (k == name) return v;
    return name;
}
std::string field_help(const std::string& name) {
    const auto it = kHelp.find(name);
    return it == kHelp.end() ? "" : it->second;
}
std::string field_unit(const std::string& name) {
    const auto it = kUnits.find(name);
    return it == kUnits.end() ? "" : it->second;
}
std::optional<double> scale_exp(const std::string& name) { return velocity_scale_exp(name); }
int ncomp_of(const std::string& name, int dim) {
    if (dim == 2)
        if (auto it = kNcomp2d.find(name); it != kNcomp2d.end()) return it->second;
    const Field* f = field(name);
    return f ? f->ncomp : 1;
}
std::vector<std::string> components(const std::string& name, int ncomp, int dim) {
    if (ncomp <= 1) return {"value"};
    if (dim == 2)
        if (auto it = kComponents2d.find(name); it != kComponents2d.end()) return it->second;
    if (dim != 2)
        if (auto it = kComponents.find(ncomp); it != kComponents.end()) return it->second;
    std::vector<std::string> out;
    for (int i = 0; i < ncomp; i++) out.push_back(std::to_string(i + 1));
    return out;
}
ComponentRule component_rule(const std::string& name, int ncomp, int dim, const std::string& component) {
    using Kind = ComponentRule::Kind;
    if (ncomp <= 1) return {};
    const auto comps = components(name, ncomp, dim);
    const auto it = std::find(comps.begin(), comps.end(), component);
    const std::string& shown = it == comps.end() ? comps[0] : *it;
    auto kind = [](const std::string& c) {
        return c == "norm" ? Kind::norm : c == "magnitude" ? Kind::magnitude : c.rfind("trace", 0) == 0 ? Kind::trace : Kind::one;
    };
    ComponentRule r{kind(shown), 0};
    if (r.kind == Kind::trace) r.at = int(std::lround(std::sqrt(double(ncomp))));
    if (r.kind == Kind::one) r.at = int(std::find(comps.begin(), comps.end(), shown) - comps.begin()) - (kind(comps[0]) != Kind::one);
    return r;
}
bool is_gradient_field(const std::string& name) { return kGradient.count(name) > 0; }
bool is_curl_field(const std::string& name) { return kCurl.count(name) > 0; }
bool is_shear_field(const std::string& name) { return name == "shear" || name == "shear_streams" || name == "shear_rho"; }
bool is_vector_field(const std::string& name) { return name == "velocity" || name == "velocity_rho" || is_curl_field(name); }
bool shows_vectors(const std::string& name, int ncomp, int dim) { return ncomp == dim && field_unit(name) == "km/s"; }
bool log_default_name(const std::string& name) { return kLogDefault.count(name) > 0; }
bool diverging_name(const std::string& name) { return kDiverging.count(name) > 0; }
std::string component_text(const std::string& component) {
    if (component == "value") return "—";
    if (component == "class") return "axes collapsed";
    return is_class_part(component) ? component + "s" : component;
}
std::string component_suffix(const std::string& component) {
    if (component == kVectors) return ", in-plane";
    return component == "value" || component == "class" || component.empty() ? "" : ", " + component_text(component);
}
bool is_class_part(const std::string& component) {
    return component == "class" || component == "umbilic" || component == "cusp" || component == "swallowtail";
}
double class_part(double flags, const std::string& component) {
    const int64_t m = std::isfinite(flags) ? std::llround(flags) : 0;
    if (!(m & 60)) return std::numeric_limits<double>::quiet_NaN();
    if (component == "class") return m & 32 ? 3 : m & 16 ? 2 : m & 8 ? 1 : 0;
    return m & (component == "umbilic" ? 64 : component == "cusp" ? 128 : 256) ? 1 : 0;
}
bool is_class_field(const std::string& name) { return name == "fold_class" || name == "nexus_class"; }
std::string class_cmap(const std::string& field, const std::string& component, int dim) {
    if (is_class_field(field)) return field;
    return !is_class_part(component) ? "" : component != "class" ? "flag" : dim == 2 ? "classes2d" : "classes";
}
std::string class_words(double value, const std::string& field, const std::string& component, int dim) {
    const NamedColours* c = named_colours(class_cmap(field, component, dim));
    if (!c || !std::isfinite(value)) return "no value";
    const size_t k = size_t(std::clamp(std::lround(value), 0L, long(c->names.size()) - 1));
    const std::string what = is_class_field(field) ? field_label_base(field) : component == "class" ? component_text(component) : component;
    return what + ": " + c->names[k];
}
std::string colourbar_label(const std::string& label, const std::string& field, const std::string& component, bool log) {
    const std::string unit = field_unit(field);
    if (component == "class") return component_text(component);
    return (log ? kLog10 : "") + label + component_suffix(component) + (unit.empty() ? "" : " [" + unit + "]");
}

std::optional<std::pair<int64_t, int>> grid_shape(const std::string& path, int ncomp, int dim) {
    return grid_shape_size(file_size(path), ncomp, dim);
}

// ------------------------------------------------------------------------------------------------ OutputSet
namespace {
std::atomic<int> g_searches{0};                  // how often the outputs were looked for
}

// One map asks for the settings and the manifest beside its grids a dozen times, and each look can wait for the disk. So
// they are kept as read; whether the files are still the same is looked at once a second, and after every search
struct OutputSet::Beside {
    template <class T>
    struct Kept {
        T value{};
        std::vector<FileStamp> stamps;
        std::chrono::steady_clock::time_point at;
        int search = -1;                         // (never read)
    };
    Kept<std::optional<json::object>> settings;
    Kept<std::map<std::string, std::string>> mean_field;

    template <class T, class Read>
    T get(Kept<T>& kept, const std::vector<std::string>& files, const Read& read) {
        const auto now = std::chrono::steady_clock::now();
        const int search = g_searches.load();
        {
            std::lock_guard<std::mutex> l(lock);
            if (kept.search == search && now - kept.at < std::chrono::seconds(1)) return kept.value;
        }
        std::vector<FileStamp> stamps;           // (taken before the read: a change meanwhile is seen the next time)
        for (const auto& f : files) stamps.push_back(file_stamp(f));
        {
            std::lock_guard<std::mutex> l(lock);
            if (kept.search >= 0 && kept.stamps == stamps) {
                kept.at = now;
                kept.search = search;
                return kept.value;
            }
        }
        T value = read();
        std::lock_guard<std::mutex> l(lock);
        kept = {value, std::move(stamps), now, search};
        return value;
    }

private:
    std::mutex lock;                             // (never held while the disk is read)
};

OutputSet::OutputSet(const std::string& root_, std::optional<Box> box_, std::optional<double> redshift_,
                     const std::string& title_, std::optional<int> dim_, const std::string& sim_,
                     std::optional<int64_t> snap_)
    : root(root_), dir(parent_of(root_)), prefix(prefix_of(root_)), sim(sim_), snap(snap_), box(std::move(box_)),
      redshift(redshift_), beside_(std::make_shared<Beside>()) {
    title = title_.empty() ? name_of(dir) + "/" + prefix : title_;
    std::vector<FieldFile> found;
    for (const auto& f : fields()) {
        for (bool averaged : {true, false}) {
            const std::string p = dir + "/" + prefix + "." + (averaged ? "a_" : "") + f.suffix;
            if (is_file_once(p)) {
                found.push_back({f.name, p, f.ncomp, averaged});
                break;
            }
        }
    }
    // the mean-field extras only while the stamp beside the velocity vouches for them (a later run's velocity or
    // density leaves them stale)
    if (std::any_of(found.begin(), found.end(), [](const FieldFile& f) { return extra_field(f.name) != nullptr; })) {
        std::map<std::string, std::string> vouched;
        for (const auto& f : found)
            if (f.name == "velocity") vouched = mean_field_files(f.path, 0.0);
        found.erase(std::remove_if(found.begin(), found.end(),
                                   [&](const FieldFile& f) {
                                       return extra_field(f.name) && (!vouched.count(f.name) || vouched.at(f.name) != f.path);
                                   }),
                    found.end());
    }
    std::optional<int> d = dim_ && (*dim_ == 2 || *dim_ == 3) ? dim_ : std::nullopt;
    if (!d) {
        if (auto side = sidecar()) d = dim_of(side->if_contains("dim"));
    }
    std::vector<std::pair<std::string, std::string>> paths;
    for (const auto& ff : found) paths.emplace_back(ff.name, ff.path);
    const Fit f3 = fits(paths, 3), f2 = fits(paths, 2);
    if (!d) {
        d = f3.hits > f2.hits ? 3
            : f2.hits > f3.hits ? 2
            : f3.hits ? ambiguous_dim(root, {f2.n, f2.bytes}, {f3.n, f3.bytes})
                      : 3;
    }
    dim = *d;
    n = dim == 3 ? f3.n : f2.n;
    bytes = dim == 3 ? f3.bytes : f2.bytes;
    if (n) {
        for (auto& ff : found) {
            ff.ncomp = ncomp_of(ff.name, dim);
            if (file_size(ff.path) == cells_of(n, dim) * ff.ncomp * bytes) files.push_back(ff);
        }
    }
    if (!bytes) bytes = 4;
}

const FieldFile* OutputSet::file(const std::string& name) const {
    for (const auto& f : files)
        if (f.name == name) return &f;
    return nullptr;
}

std::shared_ptr<OutputSet> OutputSet::with(const std::vector<std::string>& more) const {
    auto o = std::make_shared<OutputSet>(*this);
    for (const std::string& name : more)
        if (const Field* f = field(name); f && !has(name)) o->files.push_back({name, root + ".a_" + f->suffix, ncomp_of(name, dim), true});
    o->derived_.reset(), o->mf_reason_.reset();
    return o;
}

std::vector<std::pair<std::string, int>> OutputSet::derived_fields() const {
    if (auto known = derived_.get()) return *known;
    std::vector<std::pair<std::string, int>> d;
    if (!parent && !files.empty() && n && is_ps() && mean_field_reason().empty())
        for (const char* nm : kDerived)
            if (!has(nm)) d.emplace_back(nm, ncomp_of(nm, dim));
    if (parent && has("velocity"))                  // (a coarse copy: its output's, from the coarse velocity)
        for (const auto& f : parent->derived_fields())
            if (!has(f.first)) d.push_back(f);
    return derived_.keep(d);
}

std::vector<std::string> OutputSet::field_names() const {
    const auto der = derived_fields();
    std::vector<std::string> out;
    for (const auto& label : kLabels) {
        const std::string& nm = label.first;
        const bool d = std::any_of(der.begin(), der.end(), [&](const auto& p) { return p.first == nm; });
        if (has(nm) || d) out.push_back(nm);
    }
    return out;
}

int OutputSet::ncomp(const std::string& name) const {
    if (const FieldFile* f = file(name)) return f->ncomp;
    for (const auto& [nm, c] : derived_fields())
        if (nm == name) return c;
    return ncomp_of(name, dim);
}

std::vector<double> OutputSet::lo() const {
    if (!box) return {0.0, 0.0, 0.0};
    std::vector<double> l = box->first;
    if (l.size() == 2) l.push_back(0.0);
    return l;
}

std::vector<double> OutputSet::length() const {
    std::vector<double> out;
    if (!box) {
        out.assign(3, double(n ? n : 1));
    } else {
        for (size_t i = 0; i < box->first.size() && i < box->second.size(); i++)
            out.push_back(box->second[i] - box->first[i]);
        if (out.size() == 2) out.push_back(0.0);
    }
    if (dim == 2 && out.size() > 2) out[2] = 0.0;
    return out;
}

double OutputSet::cell(int axis, int64_t m) const {
    return length()[size_t(axis)] / double(std::max<int64_t>(1, m > 0 ? m : n));
}

bool OutputSet::equal_sides() const {
    const auto len = length();
    const auto [lo, hi] = std::minmax_element(len.begin(), len.begin() + dim);
    return *hi - *lo <= 1e-9 * *hi;
}

double OutputSet::smooth_cells(double mpc, int64_t m) const { return mpc > 0 && equal_sides() ? mpc / cell(0, m) : 0.0; }

std::optional<json::object> OutputSet::sidecar() const {
    if (auto s = beside_->get(beside_->settings, {root + ".gui.json"}, [&] { return explore::sidecar(root); })) return s;
    if (implied.empty()) return std::nullopt;
    return implied;
}

std::mutex& memo_lock() {
    static std::mutex& m = *new std::mutex;      // (never destroyed: workers may ask at exit)
    return m;
}

void OutputSet::learn_headers() const {
    (void)hubble();
    if (has("scalar")) (void)scalar_units();
}

void OutputSet::learn() const {
    (void)derived_fields();
    (void)face_gradient();
    (void)elements();
    (void)scalar_dataset();
    (void)mean_field_file("divergence");
}

bool OutputSet::is_ps() const {
    if (parent) return parent->is_ps();
    if (const auto known = ps_.get()) return *known;
    std::string est;
    if (auto s = sidecar()) {
        if (const json::value* e = s->if_contains("estimator"); e && e->is_string() &&
                                                                (e->as_string() == "ps" || e->as_string() == "dtfe"))
            est = std::string(e->as_string());
    }
    if (est.empty()) est = has("streams") || prefix.rfind("ps", 0) == 0 ? "ps" : "dtfe";
    return ps_.keep(est == "ps");
}

std::string OutputSet::estimator_label() const { return is_ps() ? "PS-DTFE" : "DTFE"; }

std::string OutputSet::type_label() const {
    const std::string lab = estimator_label();
    const std::string def = is_ps() ? kPsPrefix : kDtfePrefix;
    return prefix == def ? lab : lab + " · " + prefix;
}

std::string OutputSet::mean_field_reason() const {
    if (parent) return parent->mean_field_reason();
    if (const auto known = mf_reason_.get()) return *known;
    const auto side = sidecar().value_or(json::object{});
    const json::value* periodic = side.if_contains("periodic");
    const auto len = length();
    const double mx = *std::max_element(len.begin(), len.end());
    const double ptp = mx - *std::min_element(len.begin(), len.end());
    return mf_reason_.keep(!is_ps() ? "standard DTFE stores the mean field"
                           : dim != 3                     ? "a 2D grid"
                           : !has("velocity")             ? "no velocity grid to compute it from"
                           : (periodic && !truthy(periodic)) ? "not a periodic box"
                           : truthy(side.if_contains("window")) ? "a window of the grid, not the whole periodic box"
                           : !box                                ? "the box is not known"
                           : ptp > 1e-9 * mx                     ? "the box is not a cube"
                                                                 : "");
}

bool OutputSet::wraps() const {
    if (parent) return parent->wraps();
    const auto side = sidecar().value_or(json::object{});
    const json::value* periodic = side.if_contains("periodic");
    return !(periodic && !truthy(periodic)) && !truthy(side.if_contains("window"));
}

int64_t OutputSet::slab_first(int64_t index, int64_t k, int64_t m) const {
    if (m <= 0) m = n;
    const int64_t first = index * m / n - (k - 1) / 2;
    return wraps() ? first : std::clamp<int64_t>(first, 0, m - k);
}

// The run took the face gradient: its '.a_velDivStreams' or '.a_massFluxDiv' (each written only then, unless the run
// left it out: PS_STREAM_TWINS, PS_MASS_FLUX), else its run log's 'velocity gradient' line (fieldset run_face_gradient)
bool OutputSet::face_gradient() const {
    if (parent) return parent->face_gradient();
    if (const auto known = face_.get()) return *known;
    return face_.keep(is_ps() && (has("divergence_streams") || has("mass_flux_divergence") || run_face_gradient(root + ".runlog")));
}

// the cells a run was made with: its sidecar's (a Grids-tab run on a file), else the program call at the top of its run
// log ('RUNNING: ... --ps-elements X ...': the batch drivers')
std::string OutputSet::elements() const {
    if (parent) return parent->elements();
    if (const auto known = elements_.get()) return *known;
    std::string of;
    if (estimator_label() != "PS-DTFE") return elements_.keep(of);
    if (const auto side = sidecar()) {
        const json::value* e = side->if_contains("elements");
        if (e && e->is_string()) of = std::string(e->as_string());
    } else {
        std::ifstream in(root + ".runlog");
        std::string line;
        for (int k = 0; k < 400 && std::getline(in, line); k++) {
            if (line.find("RUNNING:") == std::string::npos) continue;
            static const std::regex el(R"(\s--ps-elements\s+(\S+))");
            std::smatch m;
            if (std::regex_search(line, m, el)) of = m[1].str();
            break;
        }
    }
    return elements_.keep(of == "delaunay" ? "" : of);
}

std::string OutputSet::gradient_family(const std::string& name, const std::string& gradient) const {
    if (!is_gradient_field(name)) return "";
    for (const auto& [nm, _] : derived_fields())
        if (nm == name) return "mean";
    if (!is_ps() || face_gradient()) return "mean";
    return gradient == "mean-field" && mean_field_reason().empty() ? "mean" : "stream";
}

std::string OutputSet::shared_gradient(const OutputSet& b, const std::string& name, const std::string& gradient) const {
    const auto same = [&](const std::string& g) { return gradient_family(name, g) == b.gradient_family(name, g); };
    return !same(gradient) && same("mean-field") ? "mean-field" : gradient;
}

bool OutputSet::from_velocity(const std::string& name, const std::string& gradient) const {
    for (const auto& [nm, _] : derived_fields())
        if (nm == name) return true;
    return gradient == "mean-field" && gradient_family(name, gradient) == "mean" && is_ps() &&
           !face_gradient();
}

std::string OutputSet::mean_field_file(const std::string& name) const { return parent ? std::string() : written_mean_field(name); }

std::string OutputSet::written_mean_field(const std::string& name) const {
    if (dim != 3 || !box || !n) return "";
    const FieldFile* vel = file("velocity");
    if (!vel) return "";
    std::vector<std::string> from{manifest_path(root_of_grid(vel->path)), vel->path, dir};       // (the folder: a grid taken away)
    for (const char* of : {"density", "gradient"})       // (which some of them are made from)
        if (const FieldFile* f = file(of)) from.push_back(f->path);
    const auto written = beside_->get(beside_->mean_field, from, [&] {
        auto files = mean_field_files(vel->path, length()[0]);
        std::erase_if(files, [&](const auto& f) { return file_size(f.second) != n * n * n * ncomp_of(f.first, 3) * bytes; });
        return files;
    });
    const auto it = written.find(name);
    return it == written.end() ? "" : it->second;
}

bool OutputSet::computes_mean_field(const std::string& name, const std::string& gradient) const {
    return from_velocity(name, gradient) && mean_field_file(name).empty();
}

double OutputSet::velocity_factor(const std::string& name) const {
    if (parent) return parent->velocity_factor(name);
    if (name == "scalar" || name == "scalar_gradient") return scalar_units().first;
    const auto e = scale_exp(name);
    if (!e || !redshift) return 1.0;
    return std::pow(1.0 / (1.0 + *redshift), *e);
}

std::optional<std::string> OutputSet::snapshot_file() const {
    if (!sim.empty()) {
        if (snap) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "/combined_%03lld.hdf5", (long long)*snap);
            if (is_file_once(dir + nm)) return dir + nm;
        }
        const auto files = combined_files(dir);
        if (!files.empty()) return files[0];
    }                                            // (a twin's or zoom's particles are in its output/ folder)
    if (auto s = sidecar())
        if (const json::value* f = s->if_contains("input_file"); f && truthy(f) && f->is_string())
            return std::string(f->as_string());
    return std::nullopt;
}

std::string OutputSet::scalar_dataset() const {
    if (const auto known = scalar_ds_.get()) return *known;
    std::string name;
    if (auto s = sidecar())
        if (const json::value* v = s->if_contains("scalar_dataset"); v && truthy(v))
            name = v->is_string() ? std::string(v->as_string()) : json::serialize(*v);
    if (name.empty()) {
        for (const char* log : {".runlog", ".a_scalar.log"}) {
            bool ok = false;
            const std::string text = read_text(root + log, ok);
            if (!ok) continue;
            auto word_ok = [](char c, bool quote) {
                return !(c == '/' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' ||
                         (quote && c == '\''));
            };
            std::string found;
            // re.findall(r"reading the scalar dataset '([^'/\s]+)'"): the last
            const std::string a = "reading the scalar dataset '";
            for (size_t p = text.find(a); p != std::string::npos; p = text.find(a, p + 1)) {
                size_t q = p + a.size(), e = q;
                while (e < text.size() && word_ok(text[e], true)) e++;
                if (e > q && e < text.size() && text[e] == '\'') found = text.substr(q, e - q);
            }
            if (found.empty()) {   // re.findall(r"--scalar-dataset[ =]+([^\s/]+)")
                const std::string b = "--scalar-dataset";
                for (size_t p = text.find(b); p != std::string::npos; p = text.find(b, p + 1)) {
                    size_t q = p + b.size();
                    const size_t q0 = q;
                    while (q < text.size() && (text[q] == ' ' || text[q] == '=')) q++;
                    if (q == q0) continue;
                    size_t e = q;
                    while (e < text.size() && word_ok(text[e], false)) e++;
                    if (e > q) found = text.substr(q, e - q);
                    // (a backtrack: '[ =]+' gives back a char when the word is empty -- then no match either)
                }
            }
            if (!found.empty()) {
                name = found;
                break;
            }
        }
    }
    return scalar_ds_.keep(name);
}

std::pair<double, std::string> OutputSet::scalar_units() const {
    if (const auto known = scalar_units_.get()) return *known;
    std::pair<double, std::string> out{1.0, ""};
    const std::string name = scalar_dataset();
    const auto src = name.empty() ? std::nullopt : snapshot_file();
    if (src) {
        try {
            h5::quiet();
            h5::Id f = h5::open_file(*src);
            std::vector<std::string> groups = h5::members(f);
            std::sort(groups.begin(), groups.end());
            std::optional<h5::Id> ds;
            for (const auto& g : groups)
                if (g.rfind("PartType", 0) == 0 && h5::is_group(f, g) && h5::exists(f, g + "/" + name)) {
                    ds = h5::open_dataset(f, g + "/" + name);
                    break;
                }
            const double a = h5::header_value(f, "Time").value_or(0.0);
            if (ds && h5::has_attr(*ds, "a_scaling") && h5::has_attr(*ds, "h_power_applied") && a > 0) {
                const auto it = kScalarUnits.find(name);
                out = {std::pow(a, h5::attr_doubles(*ds, "a_scaling").at(0)), it == kScalarUnits.end() ? "" : it->second};
            }
        } catch (...) {
            return {1.0, ""};       // (not kept: the next look tries again, as grids.scalar_units)
        }
    }
    return scalar_units_.keep(out);
}

std::optional<double> OutputSet::hubble() const {
    if (const auto known = hubble_.get()) return *known;
    std::optional<double> h;
    std::optional<std::string> src;
    if (box) {
        bool need_mark = false;
        const auto files = sim.empty() ? std::vector<std::string>{} : combined_files(dir);
        if (!files.empty()) {
            src = files[0];
        } else if (run && run->marked && run->h > 0) {
            h = run->h;
        } else if (auto s = sidecar()) {
            if (const json::value* f = s->if_contains("input_file"); f && f->is_string() && !f->as_string().empty())
                src = std::string(f->as_string());
            need_mark = true;
        }
        if (src) {
            const auto hp = header_attr(*src, "HubbleParam");
            const auto hf = header_attr(*src, "HFreeUnits");
            if (!need_mark || hf) {
                const auto v = hp ? hp : hf;
                if (v && *v > 0.1 && *v < 2.0) h = v;
            }
        }
    }
    return h || !src ? hubble_.keep(h) : h;       // (a header without it, or not readable now: remembered_value knows which)
}

std::string OutputSet::field_key(const std::string& name) const {
    const std::string ds = name == "scalar" || name == "scalar_gradient" ? scalar_dataset() : "";
    return ds.empty() ? name : name + ":" + ds;
}

std::string OutputSet::field_label(const std::string& name, const std::string& family, std::optional<bool> qualify) const {
    if ((name == "scalar" || name == "scalar_gradient") && !scalar_dataset().empty()) {
        const std::string ds = scalar_dataset();
        const auto it = kScalarNames.find(ds);
        std::string shown = it == kScalarNames.end() ? ds : it->second, unit = scalar_units().second;
        if (name == "scalar_gradient") {
            shown += " gradient";
            unit = unit.empty() ? "" : unit + "/Mpc";
        }
        return unit.empty() ? shown : shown + " [" + unit + "]";
    }
    const std::string base = field_label_base(name);
    if (family.empty()) return base;
    const bool q = qualify ? *qualify : is_ps();
    const auto it = kQualifier.find(family);
    return q && it != kQualifier.end() ? base + " (" + it->second + ")" : base;
}

std::string compared_label(const OutputSet& a, const OutputSet& b, const std::string& name, const std::string& gradient) {
    const std::string fa = a.gradient_family(name, gradient), fb = b.gradient_family(name, gradient);
    if (fa == fb) return a.field_label(name, fa, a.is_ps() || b.is_ps());
    const auto sign = [](const std::string& f) { return kQualifier.at(f).substr(kQualifier.at(f).rfind(' ') + 1); };
    return field_label_base(name) + " (A: " + sign(fa) + ", B: " + sign(fb) + ")";
}

double simulation_box(const OutputSet& o) {
    if (o.run && o.run->box > 0) return o.run->box;
    if (const auto s = o.sidecar()) {                    // (one's own snapshot)
        const json::value* f = s->if_contains("input_file");
        const double unit = number(s->if_contains("mpc_unit")).value_or(1.0);
        if (f && f->is_string())
            if (const auto b = header_value(std::string(f->as_string()), "BoxSize"); b && *b > 0) return *b / (unit > 0 ? unit : 1.0);
    }
    return o.length()[0];
}

bool OutputSet::diverging(const std::string& name, const std::string& component) const {
    if (component == "norm" || component == "magnitude" || component == kVectors) return false;
    return diverging_name(name) || (name == "scalar" && kSignedScalars.count(scalar_dataset()));
}

bool OutputSet::log_default(const std::string& name, const std::string& component) const {
    return (component == "magnitude" && is_shear_field(name)) || log_default_name(name) || (name == "scalar" && kLogScalars.count(scalar_dataset()));
}

// ------------------------------------------------------------------------------------------------ discovery
std::optional<json::object> sidecar(const std::string& root) {
    // (asked for a hundred times when a preset is chosen: read again only when the file is another)
    struct Seen {
        FileStamp at;
        std::optional<json::object> what;
    };
    static std::mutex& lock = *new std::mutex;                       // (never destroyed: workers may ask at exit)
    static auto& seen = *new std::map<std::string, Seen>;
    const std::string path = root + ".gui.json";
    const FileStamp at = file_stamp(path);
    if (!at.ok()) return std::nullopt;
    {
        std::lock_guard<std::mutex> l(lock);
        if (const auto it = seen.find(path); it != seen.end() && it->second.at == at) return it->second.what;
    }
    std::optional<json::object> what;
    if (const auto v = read_json_file(path); v && v->is_object()) what = v->as_object();
    std::lock_guard<std::mutex> l(lock);
    seen[path] = Seen{at, what};
    return what;
}

std::optional<Box> custom_box(const json::object& s) {
    const auto unit_v = number(s.if_contains("mpc_unit"));
    const double unit = truthy(s.if_contains("mpc_unit")) && unit_v ? *unit_v : 1.0;
    const int dim = dim_of(s.if_contains("dim")).value_or(3);
    auto nums = [](const json::value* v) {
        std::vector<double> out;
        if (v && v->is_array())
            for (const auto& x : v->as_array())
                if (auto d = number(&x)) out.push_back(*d);
        return out;
    };
    std::vector<double> box = truthy(s.if_contains("box_mpc")) ? nums(s.if_contains("box_mpc")) : std::vector<double>{};
    const auto raw = nums(s.if_contains("box"));
    if (int(box.size()) != 2 * dim && int(raw.size()) == 2 * dim) {
        box.clear();
        for (double v : raw) box.push_back(v / unit);
    }
    if (int(box.size()) != 2 * dim) {
        const json::value* f = s.if_contains("input_file");
        if (f && f->is_string() && !f->as_string().empty()) {
            box.clear();
            if (const auto b = header_attr(std::string(f->as_string()), "BoxSize"))
                for (int i = 0; i < dim; i++) {
                    box.push_back(0.0);
                    box.push_back(*b / unit);
                }
        }
    }
    // (--grid-window: the grid is that part of the box, Mpc, out to whole cells of the box's grid)
    if (const auto window = nums(s.if_contains("window")); int(window.size()) == 2 * dim) {
        const auto cells = number(s.if_contains("grid"));
        bool known = int(box.size()) == 2 * dim && cells && *cells >= 1;
        for (int i = 0; known && i < dim; i++) known = box[size_t(2 * i)] == 0 && box[size_t(2 * i + 1)] == box[1];
        box = known ? runs::window_edges(window, box[1], int64_t(*cells)) : window;
    }
    if (int(box.size()) != 2 * dim) return std::nullopt;
    Box out;
    for (int i = 0; i < dim; i++) {
        out.first.push_back(box[size_t(2 * i)]);
        out.second.push_back(box[size_t(2 * i + 1)]);
    }
    return out;
}

std::optional<double> custom_redshift(const json::object& s) {
    if (const json::value* z = s.if_contains("redshift")) {
        if (z->is_null()) return std::nullopt;
        return number(z);
    }
    const json::value* f = s.if_contains("input_file");
    if (!f || !f->is_string() || f->as_string().empty()) return std::nullopt;
    const auto t = number(s.if_contains("input_type"));
    if (truthy(s.if_contains("input_type")) && t && int64_t(*t) != 105) return std::nullopt;
    return header_attr(runlog::expand_user(std::string(f->as_string())), "Redshift");
}

std::string output_group(const OutputSet& o) {
    if (!o.group.empty()) return o.group;
    return o.sim.empty() ? std::string(kGroupCustom) : o.sim;
}

std::string output_root_of(const std::string& file) {
    const std::string dir = parent_of(file), name = prefix_of(file);
    auto ends = [&](const std::string& tail) {
        return name.size() > tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
    };
    if (ends(".gui.json")) return dir + "/" + name.substr(0, name.size() - 9);
    for (const auto& f : fields())
        for (const std::string& sfx : {"." + std::string("a_") + f.suffix, "." + f.suffix})
            if (ends(sfx)) return dir + "/" + name.substr(0, name.size() - sfx.size());
    return dir + "/" + stem(name);               // (no grid suffix has a dot)
}

std::vector<std::string> output_roots_in(const std::string& folder) {
    std::set<std::string> roots;
    std::error_code ec;
    // (a disk that fails on the way: what was found till then)
    for (std::filesystem::directory_iterator it(runlog::expand_user(folder), ec), end; !ec && it != end; it.increment(ec)) {
        const auto& e = *it;
        std::error_code not_one;
        if (!e.is_regular_file(not_one)) continue;
        const std::string name = e.path().filename().generic_string();
        for (const auto& f : fields()) {
            bool hit = false;
            for (const std::string& sfx : {"." + std::string("a_") + f.suffix, "." + f.suffix})
                if (name.size() > sfx.size() && name.compare(name.size() - sfx.size(), sfx.size(), sfx) == 0) {
                    roots.insert(e.path().parent_path().generic_string() + "/" + name.substr(0, name.size() - sfx.size()));
                    hit = true;
                    break;
                }
            if (hit) break;
        }
    }
    return {roots.begin(), roots.end()};
}

std::shared_ptr<OutputSet> opened_output(const std::string& root) {
    const json::object s = sidecar(root).value_or(json::object{});
    auto o = std::make_shared<OutputSet>(root, custom_box(s), custom_redshift(s),
                                         "opened · " + name_of(parent_of(root)) + "/" + prefix_of(root),
                                         dim_of(s.if_contains("dim")));
    o->group = kGroupOpened;
    return o;
}

runs::Kind output_kind(const OutputSet& o) {
    if (o.group == kGroupOpened) return runs::Kind::opened;
    if (o.sim.empty()) return runs::Kind::custom;
    return o.run ? o.run->kind : runs::Kind::other;
}

std::string method_label(const OutputSet& o) {
    if (!o.is_ps()) return "Standard DTFE";
    std::string s = o.estimator_label();
    const auto side = o.sidecar().value_or(json::object{});
    const std::string el = o.elements();
    if (el == "quadratic") s += ", curved cells";
    else if (el == "lattice-linear") s += ", straight cells";
    else if (el == "smooth") s += " Smooth";
    if (truthy(side.if_contains("window"))) s += ", a window";
    return s;
}

int64_t output_bytes(const OutputSet& o) {
    int64_t n = 0;
    for (const auto& f : o.files) n += std::max<int64_t>(0, file_size(f.path));
    return n;
}

double output_date(const OutputSet& o) {
    if (o.files.empty()) return 0;
    const FileStamp s = file_stamp(o.files.front().path);
    return s.ok() ? double(s.mtime_ns) * 1e-9 : 0;
}

namespace {
bool sim_before(const OutputSet& a, const OutputSet& b, bool& same) {
    const runs::Kind ka = output_kind(a), kb = output_kind(b);
    same = false;
    if (ka != kb) return ka < kb;
    const std::string ga = output_group(a), gb = output_group(b);
    if (ga == gb) {
        same = true;
        return false;
    }
    if (a.run && b.run) return runs::run_less(*a.run, *b.run);
    return sim_less(ga, gb);
}
}  // namespace

std::string output_moment(const OutputSet& o) {
    char b[48];
    if (o.sim.empty()) return o.dir;
    if (o.snap) {
        std::snprintf(b, sizeof b, "%09lld", (long long)*o.snap);
        return b;
    }
    if (o.redshift) {                            // (the earliest first, as the numbers)
        std::snprintf(b, sizeof b, "a%.6f", 1.0 / (1.0 + *o.redshift));
        return b;
    }
    return "~" + o.dir;
}

bool output_less(const OutputSet& a, const OutputSet& b) {
    bool same = false;
    const bool before = sim_before(a, b, same);
    if (!same) return before;
    const std::string ma = output_moment(a), mb = output_moment(b);
    if (ma != mb) return ma < mb;
    if (a.n != b.n) return a.n > b.n;
    const bool pa = a.is_ps(), pb = b.is_ps();
    if (pa != pb) return pa;
    return a.root < b.root;
}

std::vector<std::shared_ptr<const OutputSet>> output_sims(const std::vector<std::shared_ptr<const OutputSet>>& outputs) {
    std::vector<std::shared_ptr<const OutputSet>> out;
    std::set<std::string> seen;
    for (const auto& o : outputs)
        if (o && seen.insert(output_group(*o)).second) out.push_back(o);
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        bool same = false;
        return sim_before(*a, *b, same);
    });
    return out;
}

namespace {
bool has_suffix(const std::string& s, const char* x) {
    const size_t n = std::strlen(x);
    return s.size() > n && s.compare(s.size() - n, n, x) == 0;
}
bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}
int digits_at_end(const std::string& s) {        // 'snapshot_012', '012' -> 12; -1
    size_t k = s.size();
    while (k > 0 && std::isdigit((unsigned char)s[k - 1])) k--;
    return k == s.size() || s.size() - k > 6 ? -1 : std::stoi(s.substr(k));
}

// a density grid the search found: '<dir>/<prefix>.a_den' or '.den'
struct Hit : runs::Found {
    std::string prefix;
    bool averaged = true;
};
bool density_file(const std::string& name) { return has_suffix(name, ".a_den") || has_suffix(name, ".den"); }

// the run's own snapshot these grids are of: the one the sidecar names, else what the folder or the file is called
std::optional<int> own_snapshot(const Hit& h, const runs::Run& run, const json::object& side) {
    if (const json::value* f = side.if_contains("input_file"); f && f->is_string()) {
        const std::string name = name_of(std::string(f->as_string()));
        if (name.rfind("snapshot_", 0) == 0) {
            const int n = digits_at_end(stem(name));
            if (n >= 0) return n;
        }
    }
    const std::string folder = name_of(h.dir);
    if (h.snapdir && all_digits(folder.substr(8))) return runs::own_number(run, digits_at_end(folder));
    if (h.prefix.rfind("snapshot_", 0) == 0 || h.prefix.rfind("snap_", 0) == 0) return digits_at_end(h.prefix);
    if (all_digits(folder) && h.dir != run.folder) return digits_at_end(folder);     // (a box set's grids/NNN)
    if (run.redshifts.size() == 1) return 0;
    return std::nullopt;
}

class Finder {
public:
    explicit Finder(const std::set<std::string>& only) : only_(only) {}
    std::vector<std::pair<std::string, std::shared_ptr<OutputSet>>> out;

    // every density grid under 'top': the TNG layout's in the order of tests/reference/gui/grids.py, then the others
    void data_root(const std::string& top) {
        std::vector<Hit> hits = density_grids(top, runs::kSearchDepth);
        auto rank = [](const Hit& h) {
            if (!h.snapdir || h.level < 2 || h.level > 3) return 4;
            return (h.averaged ? 0 : 2) + (h.level == 2 ? 0 : 1);
        };
        std::stable_sort(hits.begin(), hits.end(), [&](const Hit& a, const Hit& b) { return rank(a) < rank(b); });
        for (const auto& h : hits) {
            stop_if_cancelled();
            simulation(h, top);
        }
    }

    // a custom output folder: its own grids are custom snapshots', those of the runs below it belong to the runs
    void custom_dir(const std::string& d) {
        std::vector<Hit> hits = density_grids(d, 3);
        std::stable_sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.averaged > b.averaged; });
        for (const auto& h : hits)
            if (!h.marked && !h.snapdir && h.level == 0) custom(h);
        for (const auto& h : hits)
            if (h.marked || h.snapdir) simulation(h, d);
        for (const auto& h : hits)
            if (!h.marked && !h.snapdir && h.level > 0) custom(h);       // (~/Lamina/Own files/<name>/...)
    }

    // two simulations of one name in different places: told apart by the folder they are in
    void tell_apart() {
        std::map<std::string, std::set<std::string>> places;
        for (const auto& [t, o] : out)
            if (o->run && o->run->marked) places[o->sim].insert(o->run->folder);
        for (const auto& [t, o] : out)
            if (o->run && o->run->marked && places[o->sim].size() > 1)
                o->group = o->sim + " (" + parent_of(o->run->folder) + ")";
    }

private:
    const std::set<std::string>& only_;
    std::set<std::string> seen_;
    std::map<std::string, std::shared_ptr<runs::Run>> runs_;
    std::map<std::string, std::pair<std::optional<Box>, std::optional<double>>> boxes_;

    std::vector<Hit> density_grids(const std::string& top, int depth) const {
        std::vector<Hit> hits;
        auto take = [&](const std::vector<runs::Found>& found) {
            for (const auto& f : found)
                for (const bool averaged : {true, false})
                    for (const auto& name : f.files)
                        if (has_suffix(name, ".a_den") == averaged && (only_.empty() || only_.count(lamina_in(f.dir, stem(name)))))
                            hits.push_back({f, stem(name), averaged});
        };
        if (only_.empty()) take(runs::search(top, depth, density_file));
        std::set<std::string> folders;
        for (const auto& root : only_)
            if (const std::string dir = parent_of(root); folders.insert(dir).second && (dir + "/").rfind(lamina_in(top, ""), 0) == 0) {
                auto found = runs::search(top, depth, density_file, dir);
                std::erase_if(found, [&](const auto& f) { return f.dir != dir; });      // (one on the way to it)
                take(found);
            }
        return hits;
    }

    std::shared_ptr<runs::Run> run_at(const std::string& folder) {
        auto& r = runs_[folder];
        if (!r) r = runs::read_run(folder);
        return r;
    }

    void custom(const Hit& h) {
        const std::string key = lamina_in(h.dir, h.prefix);
        if (!seen_.insert(key).second) return;
        const json::object s = explore::sidecar(key).value_or(json::object{});
        auto o = std::make_shared<OutputSet>(key, custom_box(s), custom_redshift(s),
                                             "own file · " + h.prefix + " (" + name_of(h.dir) + ")", dim_of(s.if_contains("dim")));
        if (*o) out.emplace_back(o->title, o);
    }

    void simulation(const Hit& h, const std::string& top) {
        // grids of the user's own snapshots: in the data root itself or in its folder for them
        const bool mine = std::any_of(std::begin(runs::kOwnFiles), std::end(runs::kOwnFiles), [&](const char* name) {
            return (h.dir + "/").rfind(lamina_in(top, name) + "/", 0) == 0;
        });
        if (!h.marked && !h.snapdir && (h.level == 0 || mine)) return custom(h);
        const std::string key = lamina_in(h.dir, h.prefix), folder = name_of(h.dir);
        if (!seen_.insert(key).second) return;
        const auto run = run_at(h.run);
        const auto side = explore::sidecar(key);
        if (!boxes_.count(h.dir)) boxes_[h.dir] = tng_box(h.dir);
        auto [box, z] = boxes_[h.dir];
        std::optional<int64_t> snap;
        std::string number = h.snapdir ? folder.substr(folder.rfind('_') + 1) : "";
        if (all_digits(number)) snap = std::stoll(number);
        json::object implied;
        if (run->marked && !run->redshifts.empty()) {
            const auto own = own_snapshot(h, *run, side.value_or(json::object{}));
            if (own) {
                snap = runs::grid_number(*run, *own);
                number.clear();
                if (!side) {                     // (which cells they were made with, nothing tells: not said)
                    implied = runs::grid_settings(*run, *own);
                    for (const char* k : {"elements", "lattice_sites", "lattice_tiles", "subdivide", "smooth_sites"}) implied.erase(k);
                }
            }
        }
        const json::object s = side ? *side : implied;
        std::optional<int> dim;
        if (!s.empty()) {
            if (const auto b = custom_box(s)) box = b;
            if (const auto zs = custom_redshift(s)) z = zs;
            dim = dim_of(s.if_contains("dim"));
        }
        if (!box && run->marked && run->box > 0) box = Box{{0.0, 0.0, 0.0}, {run->box, run->box, run->box}};
        if (run->box <= 0 && box && box->second.size() == 3) run->box = box->second[0] - box->first[0];
        if (run->particles <= 0 && h.snapdir) {
            const auto files = combined_files(h.dir);
            if (!files.empty()) run->particles = std::llround(std::cbrt(dark_particles(files[0])));
        }
        if (snap && number.empty()) {
            char b[32];
            std::snprintf(b, sizeof b, "%03lld", (long long)*snap);
            number = b;
        }
        std::string title = run->name;
        if (!number.empty()) title += " · " + number;
        if (z) {
            char b[64];
            std::snprintf(b, sizeof b, " (z = %.2f)", *z);
            title += b;
        }
        title += " · " + h.prefix;
        auto o = std::make_shared<OutputSet>(key, box, z, title, dim, run->name, snap);
        o->run = run;
        o->implied = implied;
        if (*o) out.emplace_back(title, o);
    }
};
}  // namespace

bool same_output(const OutputSet& a, const OutputSet& b) {
    if (a.root != b.root || a.title != b.title || a.group != b.group || a.sim != b.sim || a.snap != b.snap || a.dim != b.dim ||
        a.n != b.n || a.bytes != b.bytes || a.box != b.box || a.redshift != b.redshift || a.implied != b.implied || !a.run != !b.run ||
        a.sidecar() != b.sidecar())
        return false;
    if (a.run && (a.run->folder != b.run->folder || a.run->name != b.run->name || a.run->kind != b.run->kind || a.run->box != b.run->box ||
                  a.run->particles != b.run->particles))
        return false;
    return std::equal(a.files.begin(), a.files.end(), b.files.begin(), b.files.end(),
                      [](const FieldFile& x, const FieldFile& y) { return x.name == y.name && x.path == y.path && x.ncomp == y.ncomp; });
}

double dark_particles(const std::string& snapshot) {
    return remembered_value(snapshot, "dark particles", [snapshot]() -> std::optional<double> {
        const h5::Gate gate;
        const h5::Id f = opened(snapshot);
        try {
            const h5::Id g = h5::open_group(f, "Header");
            const auto count = [&](const char* name) {
                const auto v = h5::has_attr(g, name) ? h5::attr_doubles(g, name) : std::vector<double>();
                return v.size() > 1 ? v[1] : 0.;
            };
            if (const double all = count("NumPart_Total") + 4294967296. * count("NumPart_Total_HighWord"); all > 0) return all;
            if (const double here = count("NumPart_ThisFile"); here > 0) return here;
        } catch (const std::exception&) {              // (its program says what is wrong with it)
        }
        return std::nullopt;
    }).value_or(0);
}

std::vector<std::pair<std::string, std::shared_ptr<OutputSet>>> find_outputs(const std::string& data_root,
                                                                             const std::vector<std::string>& extra_dirs,
                                                                             const std::set<std::string>& only) {
    g_searches++;
    Finder f(only);
    // (a folder that can hold none of 'only' is not even looked for: its disk may be asleep)
    const auto holds = [&](const std::string& top) {
        const std::string in = lamina_in(clean_path(top), "");
        return only.empty() || std::any_of(only.begin(), only.end(), [&](const std::string& r) { return r.rfind(in, 0) == 0; });
    };
    const std::string root = runlog::expand_user(data_root);
    if (!runlog::py_strip(data_root).empty() && holds(root) && is_dir(root)) f.data_root(clean_path(root));
    for (const auto& d : extra_dirs)
        if (holds(d) && is_dir(d)) f.custom_dir(clean_path(d));
    f.tell_apart();
    return std::move(f.out);
}

bool sim_less(const std::string& a, const std::string& b) {
    // re.split(r'(\d+)', name): text and numbers alternate, text first; text lowercased, numbers as numbers
    auto key = [](const std::string& s) {
        std::vector<std::pair<std::string, long double>> k;   // (text, -1) or ("", number)
        size_t i = 0;
        std::string text;
        while (i <= s.size()) {
            if (i < s.size() && std::isdigit((unsigned char)s[i])) {
                k.emplace_back(text, -1);
                text.clear();
                size_t j = i;
                while (j < s.size() && std::isdigit((unsigned char)s[j])) j++;
                k.emplace_back("", std::stold(s.substr(i, j - i)));
                i = j;
            } else if (i == s.size()) {
                k.emplace_back(text, -1);
                break;
            } else {
                text += ascii::lower(s[i]);
                i++;
            }
        }
        return k;
    };
    const auto ka = key(a), kb = key(b);
    for (size_t i = 0; i < ka.size() && i < kb.size(); i++) {
        if (ka[i].second < 0) {
            if (ka[i].first != kb[i].first) return ka[i].first < kb[i].first;
        } else if (ka[i].second != kb[i].second) {
            return ka[i].second < kb[i].second;
        }
    }
    return ka.size() < kb.size();
}

}  // namespace lamina::explore
