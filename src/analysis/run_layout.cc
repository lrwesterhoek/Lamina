// The folder layout every run's grids share, and what a run folder is. See run_layout.h.
#include "run_layout.h"

#include "../posix_compat.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "jobs.h"
#include "quijote.h"
#include "runlog.h"
#include "twin_presets.h"
#include "util.h"

namespace lamina::runs {

namespace fs = std::filesystem;

namespace {

constexpr double kTngH = 0.6774;
constexpr const char* kMarkers[] = {"twin.json", "zoom.json", "quijote.json"};

bool starts(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
bool ends(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}
bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}
bool is_file(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}
bool is_dir(const fs::path& p) {
    std::error_code ec;
    return fs::is_directory(p, ec);
}
std::string nnn(int n) {
    char b[24];
    std::snprintf(b, sizeof b, "%03d", n);
    return b;
}
std::string absolute(const std::string& p) {
    std::error_code ec;
    return lamina_folder(fs::absolute(runlog::expand_user(p), ec).lexically_normal().generic_string());
}

std::optional<json::object> marker(const fs::path& file) {
    if (!is_file(file)) return std::nullopt;
    const auto v = read_json_file(file.generic_string());
    if (!v || !v->is_object()) return std::nullopt;
    return v->as_object();
}
double num(const json::object& o, const char* key, double none = 0) {
    const json::value* v = o.if_contains(key);
    return v && v->is_number() ? v->to_number<double>() : none;
}
std::string text(const json::object& o, const char* key) {
    const json::value* v = o.if_contains(key);
    return v && v->is_string() ? std::string(v->as_string()) : "";
}
const json::object* sub(const json::object& o, const char* key) {
    const json::value* v = o.if_contains(key);
    return v ? v->if_object() : nullptr;
}
std::string short_num(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.4g", v);
    return b;
}

// the snapshots' redshifts, output 000 (the earliest) first
std::vector<double> redshifts_of(const json::object& o) {
    std::vector<double> z;
    if (const json::value* v = o.if_contains("redshifts"); v && v->is_array())
        for (const auto& x : v->as_array())
            if (x.is_number()) z.push_back(x.to_number<double>());
    std::sort(z.begin(), z.end(), std::greater<double>());
    return z;
}

// what a run's cosmology and initial conditions differ in from the box it is a twin of
std::string variant_of(const json::object& o) {
    std::string out;
    if (const json::value* v = o.if_contains("inverted"); v && v->is_bool() && v->as_bool()) out = "inverted";
    if (const json::object* c = sub(o, "cosmology")) {
        auto add = [&](const std::string& w) { out += (out.empty() ? "" : ", ") + w; };
        if (const double om = num(*c, "Omega_m", kTwinOmegaM); om != kTwinOmegaM) add("Omega_m = " + short_num(om));
        if (const double s8 = num(*c, "sigma_8", kTwinSigma8); s8 != kTwinSigma8) add("sigma_8 = " + short_num(s8));
        const double w0 = num(*c, "w0", -1), wa = num(*c, "wa");
        std::string de;
        if (num(*c, "Omega_L", 1) == 0) de = "no dark energy";
        else if (w0 != -1 || wa != 0) de = "w0 = " + short_num(w0) + (wa != 0 ? ", wa = " + short_num(wa) : "");
        if (!de.empty()) add(de);
    }
    return out;
}

// 'TNG100-3-Dark' and the like: the box and the dark matter particles per axis
bool tng_name(const std::string& name, Run& r) {
    struct Box {
        const char* name;
        double mpc_h;
        int64_t particles;                       // of level 1; each level halves it
    };
    static const Box kBoxes[] = {{"TNG50-", 35, 2160}, {"TNG100-", 75, 1820}, {"TNG300-", 205, 2500}};
    for (const auto& b : kBoxes) {
        const std::string head = b.name;
        if (!starts(name, head) || name.size() <= head.size() || !std::isdigit((unsigned char)name[head.size()])) continue;
        r.kind = Kind::tng;
        r.h = kTngH;
        const std::string rest = name.substr(head.size());
        if (rest.size() == 1 || rest.substr(1) == "-Dark") {
            r.box = b.mpc_h / kTngH;
            r.particles = b.particles >> (rest[0] - '1');
        }
        return true;
    }
    if (!starts(name, "TNG-Cluster")) return false;
    r.kind = Kind::tng;
    r.h = kTngH;
    return true;
}

// the folder's own name; a part of something larger (a zoom inside its twin's folder, a box of a set) with that in front
std::string name_of(const fs::path& folder, Kind kind) {
    std::string name = folder.filename().generic_string();
    const fs::path up = folder.parent_path();
    if (kind == Kind::box_set) return up.filename().generic_string() + "-" + (starts(name, "box-") ? name.substr(4) : name);
    if (kind == Kind::zoom && is_file(up / "twin.json")) return up.filename().generic_string() + "-" + name;
    return name;
}

std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream in(s);
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

// 'snapshot_NNN.hdf5' -> NNN
std::optional<int> snapshot_number(const std::string& name) {
    if (!starts(name, "snapshot_") || !ends(name, ".hdf5") || name.size() <= 14) return std::nullopt;
    const std::string n = name.substr(9, name.size() - 14);
    if (!all_digits(n) || n.size() > 6) return std::nullopt;
    return std::stoi(n);
}

// folders that hold no grids of a run, and many files: not looked into
bool skipped(const std::string& name) {
    if (name.empty() || name[0] == '.' || name == "$RECYCLE.BIN" || name == "System Volume Information") return true;
    if (starts(name, "coarse") && all_digits(name.substr(6))) return true;             // reduced copies of the grids
    if (name == "bricks" || name.find("_stack_") != std::string::npos) return true;    // tiled copies, slice stacks
    if (starts(name, "groups_") || name == "Merger Trees" || name == "postprocessing") return true;
    return ends(name, ".partial");
}
bool solver_folder(const std::string& name) {
    static const std::set<std::string> kNames = {"ics", "output", "pm", "tree", "gadget4", "swift", "marks", "tables", "logs"};
    return kNames.count(name) > 0;
}

// a folder made to hold grids, not named after a simulation
bool grids_folder(const std::string& name) {
    static const std::set<std::string> kNames = {"lamina", "grids", "output", "out", "ps", "dtfe"};
    return kNames.count(name) > 0;
}

}  // namespace

const char* kind_title(Kind k) {
    switch (k) {
        case Kind::tng: return "TNG";
        case Kind::twin: return "Twins";
        case Kind::gpc: return "1 Gpc boxes";
        case Kind::zoom: return "Cluster zooms";
        case Kind::box_set: return "Box sets";
        case Kind::quijote: return "Quijote";
        case Kind::other: return "Other simulations";
        case Kind::custom: return "Own files";
        case Kind::opened: return "Opened files";
    }
    return "";
}

const char* kind_name(Kind k) {
    switch (k) {
        case Kind::twin: return "Twin";
        case Kind::gpc: return "1 Gpc box";
        case Kind::zoom: return "Cluster zoom";
        case Kind::box_set: return "Box of a set";
        case Kind::other: return "Other";
        case Kind::custom: return "Own file";
        case Kind::opened: return "Opened file";
        default: return kind_title(k);
    }
}

const char* kind_key(Kind k) {
    switch (k) {
        case Kind::tng: return "tng";
        case Kind::twin: return "twin";
        case Kind::gpc: return "gpc";
        case Kind::zoom: return "zoom";
        case Kind::box_set: return "box-set";
        case Kind::quijote: return "quijote";
        case Kind::other: return "other";
        case Kind::custom: return "custom";
        case Kind::opened: return "opened";
    }
    return "";
}

std::string Run::size_text() const {
    std::string s;
    char b[64];
    if (box > 0) {
        std::snprintf(b, sizeof b, "%.4g Mpc", box);
        s = b;
    }
    if (particles > 0) s += (s.empty() ? "" : ", ") + std::to_string(particles) + "³ particles";
    return s;
}

std::shared_ptr<Run> read_run(const std::string& folder_in) {
    auto r = std::make_shared<Run>();
    r->folder = absolute(folder_in);
    const fs::path dir(r->folder);
    r->name = dir.filename().generic_string();
    if (const auto q = marker(dir / "quijote.json")) {
        r->marked = true;
        r->kind = Kind::quijote;
        if (const json::object* p = sub(*q, "parameters")) r->h = num(*p, "h");
        if (r->h > 0) r->box = num(*q, "box_mpc_h") / r->h;
        r->particles = std::llround(std::cbrt(num(*q, "particles")));
        return r;
    }
    const auto twin = marker(dir / "twin.json"), zoom = marker(dir / "zoom.json");
    if (twin || zoom) {
        const json::object& o = zoom ? *zoom : *twin;
        r->marked = true;
        r->h = kTngH;
        if (const json::object* c = sub(o, "cosmology"); c && num(*c, "h") > 0) r->h = num(*c, "h");
        r->box = num(o, "box_mpc_h") / r->h;
        r->particles = int64_t(num(o, "particles"));
        r->redshifts = redshifts_of(o);
        r->variant = variant_of(o);
        r->flags = text(o, "ps_dtfe");
        if (zoom) {
            r->kind = Kind::zoom;
            if (const json::object* p = sub(o, "parent")) r->particles = int64_t(num(*p, "particles") * std::max(1.0, num(o, "refine", 1)));
        } else {
            r->kind = is_file(dir.parent_path() / "set.json") ? Kind::box_set
                      : text(o, "sim") == "Gpc" || r->box > 900 ? Kind::gpc
                                                                : Kind::twin;
        }
        r->name = name_of(dir, r->kind);
        return r;
    }
    if (!tng_name(r->name, *r) && starts(r->name, "Quijote-")) r->kind = Kind::quijote;
    return r;
}

Kind kind_of(const std::string& path, const std::string& name) {
    if (const std::string folder = marked_folder(path); !folder.empty()) return read_run(folder)->kind;
    Run r;
    return tng_name(name, r) ? Kind::tng : starts(name, "Quijote-") ? Kind::quijote : Kind::other;
}

std::string marked_folder(const std::string& path, const std::string& top_in) {
    const std::string top = top_in.empty() ? "" : absolute(top_in);
    fs::path d(absolute(path));
    if (!is_dir(d)) d = d.parent_path();
    while (!d.empty()) {
        for (const char* m : kMarkers)
            if (is_file(d / m)) return d.generic_string();
        if (d.generic_string() == top || d == d.parent_path()) break;
        d = d.parent_path();
    }
    return "";
}

bool run_less(const Run& a, const Run& b) {
    if (a.kind != b.kind) return a.kind < b.kind;
    // boxes to a percent: a run's header and its name need not round alike; an unknown one last
    auto size = [](const Run& r) { return r.box > 0 ? std::llround(std::log(r.box) * 100) : 1000000LL; };
    if (size(a) != size(b)) return size(a) < size(b);
    if (a.particles != b.particles) return a.particles > b.particles;
    if (a.variant.empty() != b.variant.empty()) return a.variant.empty();
    if (a.name != b.name) return jobs::sim_less(a.name, b.name);
    return a.folder < b.folder;
}

std::vector<int> grid_numbers(const Run& r) {
    std::vector<int> own, tng;
    int after = 99;
    bool fits = true;
    for (size_t i = 0; i < r.redshifts.size(); i++) {
        const double z = r.redshifts[i];
        own.push_back(int(i));
        if (z < -0.01) {                         // past today: TNG has none
            tng.push_back(++after);
            continue;
        }
        const auto [n, zt] = quijote::tng_snapshot(std::max(0.0, z));
        fits = fits && std::abs(std::log((1 + zt) / (1 + std::max(0.0, z)))) <= 0.03 && (tng.empty() || n > tng.back());
        tng.push_back(n);
    }
    return fits ? tng : own;
}

int grid_number(const Run& r, int own) {
    const auto n = grid_numbers(r);
    return own >= 0 && size_t(own) < n.size() ? n[size_t(own)] : own;
}

std::optional<int> own_number(const Run& r, int number) {
    const auto n = grid_numbers(r);
    const auto it = std::find(n.begin(), n.end(), number);
    if (it != n.end()) return int(it - n.begin());
    // a folder from before this layout, numbered as the run's own snapshot is
    if (number >= 0 && size_t(number) < n.size()) return number;
    return std::nullopt;
}

std::string snapshot_file(const Run& r, int own) { return r.folder + "/output/snapshot_" + nnn(own) + ".hdf5"; }

std::vector<int> snapshots_there(const Run& r) {
    std::vector<int> out;
    std::error_code ec;
    for (fs::directory_iterator it(fs::path(r.folder) / "output", ec), end; !ec && it != end; it.increment(ec))
        if (const auto n = snapshot_number(it->path().filename().generic_string())) out.push_back(*n);
    std::sort(out.begin(), out.end());
    return out;
}

std::string snapdir(const Run& r, int own) { return r.folder + "/snapdir_" + nnn(grid_number(r, own)); }

json::object grid_settings(const Run& r, int own, const std::string& flags) {
    return grid_settings(r, own, words(flags.empty() ? r.flags : flags));
}

json::object grid_settings(const Run& r, int own, const std::vector<std::string>& flags) {
    const std::string file = snapshot_file(r, own);
    auto at = [&](const std::string& option) -> size_t {
        const auto it = std::find(flags.begin(), flags.end(), option);
        return it == flags.end() ? 0 : size_t(it - flags.begin()) + 1;       // (the place of its first value)
    };
    auto value = [&](const std::string& option) { const size_t k = at(option); return k && k < flags.size() ? flags[k] : std::string(); };

    json::object o;
    o["input_file"] = file;
    o["input_type"] = 105;
    o["mpc_unit"] = r.h > 0 ? r.h : 1.0;         // (the snapshots are in Mpc/h)
    o["dim"] = 3;
    o["periodic"] = true;
    o["estimator"] = "ps";
    std::optional<double> z;
    if (own >= 0 && size_t(own) < r.redshifts.size()) z = r.redshifts[size_t(own)];
    if (const auto zh = is_file(file) ? jobs::hdf5_redshift(file) : std::nullopt) z = zh;
    if (z) o["redshift"] = std::abs(*z) < 1e-6 ? 0.0 : *z;
    if (r.box > 0) o["box_mpc"] = json::array{0.0, r.box, 0.0, r.box, 0.0, r.box};
    const std::string elements = value("--ps-elements");
    if (!elements.empty() && elements != "delaunay") {
        o["elements"] = elements;
        o["lattice_sites"] = at("--ps-lattice-ids") ? "ids" : "positions";
        if (const std::string t = value("--ps-lattice-tiles"); all_digits(t)) o["lattice_tiles"] = std::stoll(t);
        if (const std::string s = value("--ps-subdivide"); all_digits(s)) o["subdivide"] = std::stoll(s);
        if (elements == "smooth") {
            if (const double s = std::strtod(value("--ps-smooth-sites").c_str(), nullptr); s > 0) o["smooth_sites"] = s;
            if (at("--ps-starts-as-given")) o["starts_as_given"] = true;
        }
    }
    std::string ics = r.folder + "/ics/ics.hdf5";       // (or another file given for them: a twin that shares another's)
    if (const std::string l = lamina_slashes(value("--ps-lagrangian-input")); lamina_is_abs(l) && is_file(l)) ics = l;
    if (is_file(ics) && (r.kind != Kind::zoom || o.contains("elements"))) {
        o["lagrangian"] = "separate";
        o["lagrangian_file"] = ics;
    }
    if (const std::string g = value(at("--grid") ? "--grid" : "-g"); all_digits(g)) o["grid"] = std::stoll(g);
    if (const size_t k = at("--grid-window"); k && k + 6 <= flags.size()) {
        json::array w;
        const double unit = r.h > 0 ? r.h : 1.0;
        for (size_t i = k; i < k + 6; i++) w.push_back(std::strtod(flags[i].c_str(), nullptr) / unit);
        o["window"] = w;
    }
    return o;
}

std::vector<double> window_edges(const std::vector<double>& w, double box, int64_t grid) {
    if (!(box > 0) || grid <= 0 || w.size() % 2) return w;
    std::vector<double> out;
    const double dx = box / double(grid);
    for (size_t d = 0; d + 1 < w.size(); d += 2) {           // (User_options::computePsWindow)
        double lo = std::floor(w[d] / dx + 1e-6), hi = std::max(lo + 1, std::ceil(w[d + 1] / dx - 1e-6));
        hi = std::min(hi, lo + double(grid));
        const double turns = std::floor(lo / double(grid)) * double(grid);
        out.push_back((lo - turns) * dx);
        out.push_back((hi - turns) * dx);
    }
    return out;
}

std::vector<double> cube_window(const std::vector<double>& w, double box, int64_t grid) {
    if (!(box > 0) || grid <= 0 || w.empty() || w.size() % 2) return w;
    const double dx = box / double(grid);
    double n = 1;
    for (size_t d = 0; d < w.size(); d += 2) n = std::max(n, std::round((w[d + 1] - w[d]) / dx));
    n = std::min(n, double(grid));
    std::vector<double> out;
    for (size_t d = 0; d < w.size(); d += 2) {
        const double lo = std::round(w[d] / dx);
        out.push_back((lo + 0.1) * dx);
        out.push_back((lo + n - 0.1) * dx);
    }
    return out;
}

std::string home_folder() {
    const std::string dir = runlog::expand_user("~/Lamina");
    std::error_code ec;
    return fs::exists(dir + "/Makefile", ec) ? dir + "-data" : dir;
}

std::string new_run_folder(const std::string& data_root, const std::string& family, const std::string& name) {
    const std::string root = data_root.find_first_not_of(" \t") == std::string::npos ? "" : absolute(data_root);
    if (root.empty() || !is_dir(root)) {
        const std::string mine = home_folder(), old = runlog::expand_user("~/DTFE-output");
        return (is_dir(old + "/" + name) || (is_dir(old) && !is_dir(mine)) ? old : mine) + "/" + name;
    }
    return lamina_in(root, family) + "/" + name;
}

std::string grids_folder_of(const std::string& snapshot) {
    const fs::path f(absolute(snapshot));
    if (starts(f.parent_path().filename().generic_string(), "snapdir_")) return f.parent_path().generic_string();
    const auto own = snapshot_number(f.filename().generic_string());
    if (!own || f.parent_path().filename() != "output") return "";
    const std::string run = f.parent_path().parent_path().generic_string();
    if (marked_folder(run, run).empty()) return "";
    return snapdir(*read_run(run), *own);
}

std::string ics_file(const std::string& sim_folder) {
    std::error_code ec;
    const fs::path top = sim_folder;
    for (const char* name : {"combined_ics.hdf5", "ics/combined_ics.hdf5", "ics.hdf5", "snap_ics.hdf5", "ics/ics.hdf5"})
        if (fs::is_regular_file(top / name, ec)) return (top / name).generic_string();
    for (const fs::path& dir : {top, top / "ics"}) {
        std::vector<std::string> named;                 // (TNG300-3-Dark_ics.hdf5)
        if (!fs::is_directory(dir, ec)) continue;
        for (const auto& e : fs::directory_iterator(dir, ec))
            if (const std::string n = e.path().filename().generic_string(); n.size() > 9 && n.compare(n.size() - 9, 9, "_ics.hdf5") == 0 && e.is_regular_file(ec)) named.push_back(e.path().generic_string());
        if (!named.empty()) return *std::min_element(named.begin(), named.end());
    }
    return "";
}

std::vector<Found> search(const std::string& top_in, int depth, const std::function<bool(const std::string&)>& wanted,
                          const std::string& only) {
    std::vector<Found> out;
    const std::string top = absolute(top_in);
    if (!is_dir(top)) return out;
    std::set<std::string> links;                 // the folders links have led to: each once
    int left = 20000;                            // (a data root that is a whole disk)
    std::function<void(const std::string&, int, std::string)> into = [&](const std::string& folder, int level, std::string run) {
        if (left-- <= 0) return;
        std::vector<std::string> files, dirs;
        std::error_code ec;
        for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = it->path().filename().generic_string();
            if (name[0] == '.') continue;
            std::error_code e2;
            if (!it->is_directory(e2)) {
                if (wanted(name)) files.push_back(name);
                for (const char* m : kMarkers)
                    if (name == m) run = folder;
                continue;
            }
            if (skipped(name) || (!only.empty() && !starts(lamina_in(only, ""), lamina_in(folder, name) + "/"))) continue;
            if (it->is_symlink(e2)) {
                const std::string real = fs::canonical(it->path(), e2).generic_string();
                if (e2 || starts(lamina_in(folder, ""), lamina_in(real, "")) || !links.insert(real).second) continue;
            }
            dirs.push_back(name);
        }
        std::sort(files.begin(), files.end());
        std::sort(dirs.begin(), dirs.end());
        const bool snapdir = starts(folder.substr(folder.rfind('/') + 1), "snapdir_");
        if (!files.empty()) {
            Found f{folder, level, run, !run.empty(), snapdir, std::move(files)};
            if (run.empty()) {
                fs::path at = snapdir ? fs::path(folder).parent_path() : fs::path(folder);
                while (grids_folder(at.filename().generic_string()) && at != top && at.parent_path() != top) at = at.parent_path();
                f.run = at.generic_string();
            }
            out.push_back(std::move(f));
        }
        // (nothing below a snapshot's folder but reduced copies and caches)
        if (level >= depth || (snapdir && level > 0)) return;
        for (const auto& d : dirs)
            if (run != folder || !solver_folder(d)) into(lamina_in(folder, d), level + 1, run);
    };
    into(top, 0, marked_folder(top));
    return out;
}

std::string box_table(const std::string& dir, double z, double sigma, const std::string& what) {
    char b[64];
    std::snprintf(b, sizeof b, "/tables/z%.2f_s", z);
    return dir + b + fmt_g(sigma, 4) + "_" + what + ".h5";
}

bool box_done(const std::string& dir, const std::vector<double>& redshifts, const std::vector<double>& smooth_mpc, bool streams) {
    for (double z : redshifts)
        for (double sg : smooth_mpc)
            for (const char* w : {"population", "profiles", "voids", "multistream"})
                if ((streams || std::string(w) != "multistream") && !is_file(box_table(dir, z, sg, w))) return false;
    return true;
}

namespace {
std::string hold_file(const std::string& folder) { return (fs::path(folder) / ".running").string(); }
std::runtime_error in_use(const std::string& folder, const std::string& who) {
    return std::runtime_error("A simulation is running in " + folder + (who.empty() ? "" : " (" + who + ")") + ": wait, or choose another folder");
}
}  // namespace

FolderHold::FolderHold(const std::string& folder, const std::string& program) : path_(hold_file(fs::absolute(folder).string())) {
    for (int go = 0;; ++go) {
        fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT, 0644);        // (Gadget-4 has it too: held as long as either goes on)
        if (fd_ < 0) return;
        if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
            struct stat mine, there;       // (the program before this one may just have removed the file)
            if (::fstat(fd_, &mine) == 0 && ::stat(path_.c_str(), &there) == 0 && mine.st_ino == there.st_ino) break;
            if (go >= 20) break;           // (a disk that numbers its files anew each time)
            ::close(fd_);
            continue;
        }
        const bool held = errno == EWOULDBLOCK;
        ::close(fd_);
        fd_ = -1;
        if (!held) return;
        if (go >= 5) throw in_use(folder, running_in(folder));     // (running_in() has the lock for a moment too)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const std::string who = program + ", process " + std::to_string(::getpid()) + "\n";
    if (::ftruncate(fd_, 0) != 0 || ::write(fd_, who.data(), who.size()) < 0) return;     // (only words)
}

FolderHold::~FolderHold() {
    if (fd_ < 0) return;
    std::error_code ec;
    fs::remove(path_, ec);
    ::flock(fd_, LOCK_UN);
    ::close(fd_);
#ifdef _WIN32
    fs::remove(path_, ec);                 // (an open file stays there: not its own any more, nor another program's now)
#endif
}

void refuse_running(const std::string& folder) {
    if (const std::string who = running_in(folder); !who.empty()) throw in_use(folder, who);
}

std::string running_in(const std::string& folder) {
    if (folder.empty()) return "";
    const int fd = ::open(hold_file(folder).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return "";
    std::string who;
    if (::flock(fd, LOCK_SH | LOCK_NB) == 0) {
        ::flock(fd, LOCK_UN);
    } else if (errno == EWOULDBLOCK) {
        char b[128];
        const auto n = ::read(fd, b, sizeof b);
        who = n > 0 ? std::string(b, size_t(n)) : "";
        while (!who.empty() && std::isspace(static_cast<unsigned char>(who.back()))) who.pop_back();
        if (who.empty()) who = "another program";
    }
    ::close(fd);
    return who;
}

}  // namespace lamina::runs
