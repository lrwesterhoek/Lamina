#include "explore_zoom.h"

#include "../posix_compat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <stdexcept>

#include "ascii.h"
#include "explore_slice.h"
#include "h5util.h"
#include "jobs.h"
#include "proc.h"
#include "util.h"

extern char** environ;

namespace lamina::explore {

namespace fs = std::filesystem;

namespace {
bool file_ok(const std::string& p) {
    std::error_code ec;
    return !p.empty() && fs::is_regular_file(p, ec);
}
bool dir_ok(const std::string& p) {
    std::error_code ec;
    return !p.empty() && fs::is_directory(p, ec);
}
std::string expand(const std::string& p) {
    if (!p.empty() && p[0] == '~') {
        const char* h = std::getenv("HOME");
        return std::string(h ? h : "") + p.substr(1);
    }
    return p;
}
const json::value* get(const json::object& o, const char* k) { return o.if_contains(k); }
double num_or(const json::object& o, const char* k, double d) {
    const json::value* v = get(o, k);
    if (!v || v->is_null()) return d;
    try {
        return json_num(*v);
    } catch (...) {
        return d;
    }
}
bool truthy_of(const json::object& o, const char* k, bool d) {
    const json::value* v = get(o, k);
    if (!v || v->is_null()) return d;
    if (v->is_bool()) return v->as_bool();
    if (v->is_number()) return json_num(*v) != 0;
    if (v->is_string()) return !v->as_string().empty();
    return d;
}
std::string str_of(const json::object& o, const char* k) {
    const json::value* v = get(o, k);
    return v && v->is_string() ? std::string(v->as_string()) : std::string();
}
std::string g10(double v) {                     // Python's f"{v:.10g}"
    char b[64];
    std::snprintf(b, sizeof b, "%.10g", v);
    return b;
}
std::string gfmt(double v) {                    // f"{v:g}"
    char b[64];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}
std::string exactly(double v) {                 // the fewest digits that read back as v (at least %g's)
    char b[64];
    for (int digits = 6; digits <= 17; digits++) {
        std::snprintf(b, sizeof b, "%.*g", digits, v);
        if (std::strtod(b, nullptr) == v) break;
    }
    return b;
}
// a run's lattice cells: its sidecar's 'elements', 'subdivide', 'lattice_sites' (a Grids-tab run), else the program
// call at the top of its run log ('RUNNING: ... --ps-elements X ...', a run started elsewhere); elements '' = Delaunay
struct LatticeCells {
    std::string elements, sites = "positions";
    std::string tiles;              // '--ps-lattice-tiles' as given ('' = plain ID order, 'auto' = sites 'ids_auto')
    int subdivide = 2;
    double smooth_sites = 2;        // '--ps-smooth-sites' (elements 'smooth')
    bool starts_as_given = false;   // '--ps-starts-as-given' (the same)
};
LatticeCells lattice_cells(const json::object& side, const std::string& root) {
    LatticeCells c;
    if (get(side, "elements")) {
        c.elements = str_of(side, "elements");
        if (const std::string s = str_of(side, "lattice_sites"); !s.empty()) c.sites = s;
        if (const double t = num_or(side, "lattice_tiles", 0); t > 1) c.tiles = std::to_string(int64_t(t));
        if (c.sites == "ids_auto") c.tiles = "auto";
        c.subdivide = int(num_or(side, "subdivide", 2));
        c.smooth_sites = num_or(side, "smooth_sites", 2);
        if (const auto* v = side.if_contains("starts_as_given")) c.starts_as_given = v->is_bool() && v->as_bool();
    } else {
        std::ifstream in(root + ".runlog");
        std::string line;
        for (int k = 0; k < 400 && std::getline(in, line); k++) {
            const size_t at = line.find("RUNNING:");
            if (at == std::string::npos) continue;
            std::smatch m;
            static const std::regex el(R"(\s--ps-elements\s+(\S+))"), sub(R"(\s--ps-subdivide\s+(\d+))"),
                per(R"(\s--ps-smooth-sites\s+(\S+))"), given(R"(\s--ps-starts-as-given(\s|$))"),
                ids(R"(\s--ps-lattice-ids(\s|$))"), tiles(R"(\s--ps-lattice-tiles\s+(\S+))");
            if (std::regex_search(line, m, el)) c.elements = m[1].str();
            if (std::regex_search(line, m, sub)) c.subdivide = std::stoi(m[1].str());
            if (std::regex_search(line, m, per)) c.smooth_sites = std::strtod(m[1].str().c_str(), nullptr);
            if (std::regex_search(line, given)) c.starts_as_given = true;
            if (std::regex_search(line, ids)) {
                c.sites = "ids";
                // the ID order: tile by tile (a number: the sites need no initial positions) or found ('auto': it does)
                if (std::regex_search(line, m, tiles) && m[1].str() != "1") c.tiles = m[1].str();
                if (c.tiles == "auto") c.sites = "ids_auto";
            }
            break;
        }
    }
    if (c.elements == "delaunay") c.elements.clear();
    return c;
}
}  // namespace

// ------------------------------------------------------------------------------------------- the snapshot behind
std::vector<std::string> ic_search_roots(const std::string& data_root, const std::vector<std::string>& extra) {
    std::vector<std::string> out;
    for (const auto& r : extra)
        if (r.find_first_not_of(" \t") != std::string::npos) out.push_back(expand(r));
#ifdef __APPLE__
    std::string name = data_root;
    while (name.size() > 1 && name.back() == '/') name.pop_back();
    name = data_root.find_first_not_of(" \t") == std::string::npos ? "" : fs::path(expand(name)).filename().generic_string();
    if (!name.empty()) {
        std::error_code ec;
        std::vector<std::string> vols;
        for (const auto& e : fs::directory_iterator("/Volumes", ec)) vols.push_back(e.path().generic_string());
        std::sort(vols.begin(), vols.end());
        for (const auto& v : vols) out.push_back(v + "/" + name);
    }
#else
    (void)data_root;
#endif
    return out;
}

std::string find_ics(const std::string& sim_dir, const std::vector<std::string>& roots) {
    const fs::path d(sim_dir);
    const std::string own = (d / kIcFile).generic_string();
    if (file_ok(own)) return own;
    const std::string sim = d.filename().generic_string(), fam = d.parent_path().filename().generic_string();
    std::vector<std::string> seen;
    for (const auto& r : roots)
        for (const fs::path& dd : {fs::path(r) / fam / sim, fs::path(r) / sim}) {
            const std::string f = (dd / kIcFile).generic_string();
            if (std::find(seen.begin(), seen.end(), f) != seen.end()) continue;
            seen.push_back(f);
            if (file_ok(f)) return f;
        }
    return "";
}

std::optional<bool> has_initial_coordinates(const std::string& snapshot) {
    try {
        const auto found = remembered_value(snapshot, "initial-coordinates", [snapshot]() -> std::optional<double> {
            h5::quiet();
            h5::Id f = h5::open_file(snapshot);      // (one that does not open now is asked again: nothing remembered)
            for (int t = 0; t < 6; t++) {
                const std::string g = "PartType" + std::to_string(t);
                if (h5::is_group(f, g) && h5::exists(f, g + "/InitialCoordinates")) return 1;
            }
            return 0;
        });
        return found ? std::optional<bool>(*found != 0) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<ServerSettings> server_settings(const OutputSet& o, const std::string& snapshot, const std::string& ics_in,
                                              const std::vector<std::string>& ic_roots) {
    const std::string ics = file_ok(ics_in) ? ics_in : "";
    if (!snapshot.empty() && !file_ok(snapshot)) return std::nullopt;
    const OutputSet& run = o.parent ? *o.parent : o;
    if (auto s = sidecar(run.root)) {
        const std::string input = snapshot.empty() ? str_of(*s, "input_file") : snapshot;
        if (!file_ok(input)) return std::nullopt;
        const double dd = num_or(*s, "dim", 3);
        const int dim = dd == 2 ? 2 : 3;
        ServerSettings kw;
        kw.snapshot = input;
        kw.phase_space = (get(*s, "estimator") && get(*s, "estimator")->is_string() ? str_of(*s, "estimator") : "ps") == "ps";
        kw.periodic = truthy_of(*s, "periodic", true);
        kw.mpc_unit = num_or(*s, "mpc_unit", 1.0);
        kw.input_type = int(num_or(*s, "input_type", 105));
        kw.dim = dim;
        if (truthy_of(*s, "lagrangian_file", false)) kw.lagrangian_input = str_of(*s, "lagrangian_file");
        if (!ics.empty() && kw.phase_space) kw.lagrangian_input = ics;
        if (const json::value* b = get(*s, "box"); b && b->is_array() && b->as_array().size() == size_t(2 * dim)) {
            kw.options.push_back("--box");
            for (const auto& v : b->as_array()) kw.options.push_back(py_float_repr(json_num(v)));
        }
        const double alpha = num_or(*s, "alpha_shape", 3.0);
        if (!kw.periodic && kw.phase_space && alpha != 3.0) {
            kw.options.push_back("--ps-alpha-shape");
            kw.options.push_back(gfmt(alpha));
        }
        return kw;
    }
    std::string combined = snapshot;
    if (combined.empty())
        if (auto f = run.snapshot_file()) combined = *f;
    if (combined.empty() || !file_ok(combined)) return std::nullopt;
    ServerSettings kw;
    kw.snapshot = combined;
    kw.phase_space = run.is_ps();
    kw.periodic = true;
    if (kw.phase_space) {
        const std::string f = !ics.empty() ? ics : find_ics(fs::path(combined).parent_path().parent_path().generic_string(), ic_roots);
        if (!f.empty()) kw.lagrangian_input = f;
    }
    return kw;
}

TessRun tess_run(const ServerSettings& kw, int real_bytes) {
    TessRun r;
    r.snapshot = kw.snapshot, r.lagrangian = kw.phase_space ? kw.lagrangian_input : "";
    r.input_type = kw.input_type, r.mpc_unit = kw.mpc_unit.value_or(1000.0), r.periodic = kw.periodic;
    r.real_bytes = real_bytes, r.phase_space = kw.phase_space, r.dim = kw.dim;
    if (const auto b = std::find(kw.options.begin(), kw.options.end(), "--box"); kw.options.end() - b > 2 * kw.dim)
        for (int i = 1; i <= 2 * kw.dim; i++) r.box.push_back(std::atof((b + i)->c_str()));
    return r;
}

std::string ics_problem(const std::optional<ServerSettings>& kw) {
    if (!kw || !kw->phase_space) return "";
    if (!kw->lagrangian_input.empty())
        return file_ok(kw->lagrangian_input) ? "" : "Initial conditions not found (" + kw->lagrangian_input + "): choose them with ICs…";
    const std::string ext = ascii::lower(fs::path(kw->snapshot).extension().generic_string());
    if ((ext != ".hdf5" && ext != ".h5" && ext != ".hdf") || has_initial_coordinates(kw->snapshot) != std::optional<bool>(false))
        return "";
    return "Initial conditions not found: choose them with ICs…";
}

bool zoom_mean_field(const OutputSet& o) {
    if (o.face_gradient()) return true;
    if (o.derived_fields().empty()) return false;
    for (const char* n : {"gradient", "divergence", "vorticity", "shear"})
        if (o.has(n)) return false;
    return true;
}

namespace {
bool blank(const std::string& s) { return s.find_first_not_of(" \t") == std::string::npos; }
bool writable(const std::string& d) { return access(d.c_str(), W_OK) == 0; }
std::string user_cache() { return jobs::local_cache_dir() + "/tessellations"; }     // the old ~/Library/Caches/DTFE while it exists
// the folders a tessellation may be beside or on: the scratch folder, then the data's
std::vector<std::string> tessellation_places(const std::string& near, const TessFolders& folders) {
    std::vector<std::string> out;
    for (const auto& d : {blank(folders.scratch) ? std::string() : expand(folders.scratch), near})
        if (!blank(d) && dir_ok(d) && canonical_path(d).find("Mobile Documents") == std::string::npos) out.push_back(d);     // (iCloud Drive)
    return out;
}
}  // namespace

std::string default_cache_dir(const std::string& near, const TessFolders& folders) {
    if (!blank(folders.chosen)) return expand(folders.chosen);
    for (const auto& d : tessellation_places(near, folders))
        if (writable(d)) return tessellation_folder(d);
    return user_cache();
}

std::vector<std::string> kept_cache_dirs(const std::string& near, const TessFolders& folders, const std::vector<std::string>& roots) {
    std::vector<std::string> out;
    if (!blank(folders.chosen)) out.push_back(expand(folders.chosen));
    const auto both = [&](const std::string& d) {
        for (auto& f : kept_tessellation_folders(d)) out.push_back(std::move(f));
    };
    for (const auto& d : tessellation_places(near, folders)) both(d);
    out.push_back(user_cache());
    for (const auto& r : roots) both(r);
    return out;
}

std::string kept_cache_dir(const TessRun& run, const std::string& near, const TessFolders& folders,
                           const std::vector<std::string>& roots) {
    // (at its first use one that is built in parts and has no compact copies yet still takes long: a ready one first, and
    // where nothing can be written no other)
    std::string complete;
    for (const auto& d : kept_cache_dirs(near, folders, roots)) {
        const TessState st = tessellation_state(d, run);
        if (st.ready) return d;
        if (st.complete && complete.empty() && writable(d)) complete = d;
    }
    return complete.empty() ? default_cache_dir(near, folders) : complete;
}

// a lattice run's: the one that has its placed lattice
static std::string kept_lattice_dir(const std::string& snapshot, const std::string& lagrangian, bool ids, double smooth_sites,
                                    bool starts_as_given, const std::string& near, const TessFolders& folders) {
    for (const auto& d : kept_cache_dirs(near, folders))
        if (lattice_cached(d, snapshot, lagrangian, ids, smooth_sites, starts_as_given)) return d;
    return default_cache_dir(near, folders);
}

// ------------------------------------------------------------------------------------------------- the plan
std::array<int64_t, 2> zoom_cells(const ZoomRegion& z) {
    const double w0 = std::fabs(z.a0[1] - z.a0[0]), w1 = std::fabs(z.a1[1] - z.a1[0]);
    const int64_t res = std::max(1, z.res);
    if (!(w0 > 0) || !(w1 > 0)) return {res, res};
    const double dx = std::max(w0, w1) / double(res);
    return {std::max<int64_t>(1, std::llround(w0 / dx)), std::max<int64_t>(1, std::llround(w1 / dx))};
}

int64_t slab_start(const OutputSet& o, const ZoomRegion& z) {
    const int64_t k = std::max<int64_t>(1, std::min<int64_t>(z.thickness, o.n));
    return o.slab_first(z.index, k);
}

ExactPlan exact_zoom_plan(const OutputSet& o, const ZoomRegion& z, const PlanOptions& p) {
    ExactPlan plan;
    const OutputSet& run = o.parent ? *o.parent : o;
    const auto kw = server_settings(run, p.snapshot, p.ics, p.ic_roots);
    if (!kw) {
        plan.note = kNoSnapshotText;
        return plan;
    }
    const auto side = run.sidecar().value_or(json::object{});
    // a run on lattice cells: the zoom cuts the same cells again (sites from the IDs need no initial positions)
    const LatticeCells cells0 = lattice_cells(side, run.root);
    const std::string &elements = cells0.elements, &sites = cells0.sites, &tiles = cells0.tiles;
    const bool lattice = kw->phase_space && !elements.empty();
    if (const std::string why = lattice && sites == "ids" ? "" : ics_problem(kw); !why.empty()) {
        plan.note = why;
        return plan;
    }
    if (!o.box) {
        plan.note = kNoBoxText;
        return plan;
    }
    const bool ps = kw->phase_space, periodic = kw->periodic;
    const std::string prec0 = str_of(side, "precision");
    const std::string precision = prec0 == "single" || prec0 == "double" ? prec0 : "single";
    const bool flat = o.dim == 2;
    const std::string binary = (fs::path(p.repo) / jobs::binary_name(ps ? "ps" : "dtfe", precision, o.dim)).generic_string();
    if (!file_ok(binary)) {
        plan.note = fs::path(binary).filename().generic_string() + " is not built: open Settings";
        return plan;
    }
    const auto lo = o.lo(), length = o.length();
    const int axis = flat ? 2 : z.axis;
    const int64_t n = o.n;
    const int64_t k = flat ? 1 : std::max<int64_t>(1, std::min<int64_t>(z.thickness, n));
    const int64_t i0 = flat ? 0 : slab_start(o, z);
    const double cell = flat ? 0.0 : length[size_t(axis)] / double(n);
    const auto cells = zoom_cells(z);
    const std::array<double, 2> ext{std::fabs(z.a0[1] - z.a0[0]), std::fabs(z.a1[1] - z.a1[0])};
    const double dx = std::max(ext[0], ext[1]) / double(std::max(1, z.res));
    if (!(dx > 0)) {
        plan.note = kNoRegionText;
        return plan;
    }
    std::array<std::array<double, 2>, 3> region{};
    // (cells before the first are those a box further, which the programs take and wrap)
    const double first = lo[size_t(axis)] + double(i0 < 0 ? i0 + n : i0) * cell;
    if (!flat) region[size_t(axis)] = {first, first + double(k) * cell};
    const std::array<std::array<double, 2>, 2> dragged{{{std::min(z.a0[0], z.a0[1]), std::max(z.a0[0], z.a0[1])},
                                                         {std::min(z.a1[0], z.a1[1]), std::max(z.a1[0], z.a1[1])}}};
    std::vector<int64_t> grid(flat ? 2 : 3, 1);
    std::string out_dir;
    if (p.make_dir) {
        std::string tmpl = (fs::temp_directory_path() / (std::string(kZoomDirPrefix) + "XXXXXX")).generic_string();
        if (!mkdtemp(tmpl.data())) throw std::runtime_error("No temporary folder for the zoom: is the disk full?");
        out_dir = tmpl;
    } else {
        out_dir = (fs::temp_directory_path() / (std::string(kZoomDirPrefix) + "plan")).generic_string();
    }
    const std::string root = out_dir + "/zoom";
    std::vector<std::string> cmd{binary, kw->snapshot, root, "--input-format", std::to_string(kw->input_type)};
    if (kw->mpc_unit) cmd.insert(cmd.end(), {"--mpc-unit", g10(*kw->mpc_unit)});
    std::array<double, 2> e0{}, e1{};
    if (ps) {
        // the virtual full grid: the run's own cells along the slice axis (the window is the slab's cells), and
        // along the plane's axes square cells of the region's longer side / res, rounded to tile the box; the window
        // = the region's cells from its corner (choice 31)
        std::vector<int64_t> nv(3, n);
        std::array<std::array<double, 2>, 3> window{};
        for (int t = 0; t < 2; t++) {
            const int a = z.rest[size_t(t)];
            const double len = length[size_t(a)];
            const int64_t na = std::max<int64_t>(cells[size_t(t)], std::min<int64_t>(kWindowGridMax, std::llround(len / dx)));
            const double dxp = len / double(na);
            const int64_t c = std::max<int64_t>(1, std::min<int64_t>(na, std::llround(ext[size_t(t)] / dxp)));
            const int64_t c0 = std::max<int64_t>(0, std::min<int64_t>(na - c, std::llround((dragged[size_t(t)][0] - lo[size_t(a)]) / dxp)));
            nv[size_t(a)] = na;
            // the edges half a cell INSIDE the window: the program snaps them outward to the cell edges
            window[size_t(a)] = {lo[size_t(a)] + (double(c0) + 0.5) * dxp, lo[size_t(a)] + (double(c0 + c) - 0.5) * dxp};
            (t == 0 ? e0 : e1) = std::array<double, 2>{lo[size_t(a)] + double(c0) * dxp, lo[size_t(a)] + double(c0 + c) * dxp};
            grid[size_t(a)] = c;
        }
        if (!flat) {
            window[size_t(axis)] = {first + 0.25 * cell, first + (double(k) - 0.25) * cell};
            grid[size_t(axis)] = k;
        }
        cmd.push_back("--grid");
        for (size_t a = 0; a < grid.size(); a++) cmd.push_back(std::to_string(nv[a]));
        if (periodic) cmd.push_back("--periodic");
        cmd.insert(cmd.end(), kw->options.begin(), kw->options.end());
        cmd.push_back("--grid-window");
        for (size_t a = 0; a < grid.size(); a++) {
            cmd.push_back(g10(window[a][0]));
            cmd.push_back(g10(window[a][1]));
        }
        cmd.insert(cmd.end(), {"--field", "density_a", "velocity_a", "dispersion_a", "gradient_a", "--exact", "--ps-caustics"});
        plan.mass_weighted_map = !truthy_of(side, "volume_weighted", true);
        if (lattice) {
            // the run's own cells and cut (the smooth sheet's is as fine as the zoom's cells ask: the program's choice); each
            // sub-tetrahedron's own gradient (as the run's), no tessellation
            cmd.insert(cmd.end(), {"--ps-elements", elements});
            const int sub = elements == "smooth" ? 0 : cells0.subdivide;
            if (sub > 0 && sub != 2) cmd.insert(cmd.end(), {"--ps-subdivide", std::to_string(sub)});
            if (elements == "smooth") {
                if (cells0.smooth_sites != 2) cmd.insert(cmd.end(), {"--ps-smooth-sites", exactly(cells0.smooth_sites)});
                if (cells0.starts_as_given) cmd.push_back("--ps-starts-as-given");
                plan.smooth_sites = cells0.smooth_sites;
                plan.starts_as_given = cells0.starts_as_given;
            }
            if (sites == "ids" || sites == "ids_auto") cmd.push_back("--ps-lattice-ids");
            if ((sites == "ids" || sites == "ids_auto") && !tiles.empty()) cmd.insert(cmd.end(), {"--ps-lattice-tiles", tiles});
            plan.elements = elements;
            plan.subdivide = sub;
            for (int a = 0; a < 3; a++) plan.box_length[size_t(a)] = length[size_t(a)];
        } else {
            cmd.push_back(zoom_mean_field(run) ? "--face-gradient" : "--per-tet-gradient");
            if (!side.empty() ? truthy_of(side, "vertex_mass", false) : !kw->lagrangian_input.empty()) cmd.push_back("--ps-vertex-mass");
        }
        // (sites from the IDs alone: the initial conditions are not read, the run checked the IDs against them)
        const bool read_ics = !kw->lagrangian_input.empty() && !(lattice && sites == "ids");
        if (read_ics) cmd.insert(cmd.end(), {"--ps-lagrangian-input", kw->lagrangian_input});
        const double alpha = num_or(side, "alpha_shape", 3.0);
        if (!periodic && alpha != 3.0 && std::find(cmd.begin(), cmd.end(), "--ps-alpha-shape") == cmd.end())
            cmd.insert(cmd.end(), {"--ps-alpha-shape", gfmt(alpha)});
        cmd.insert(cmd.end(), {"--run-mode", "balanced"});
        plan.tess = tess_run(*kw, precision == "double" ? 8 : 4);
        const bool ids = sites == "ids" || sites == "ids_auto";
        const std::string lagrangian = read_ics ? kw->lagrangian_input : "";
        const std::string cache = expand(!blank(p.cache_dir) ? p.cache_dir
                                         : lattice ? kept_lattice_dir(kw->snapshot, lagrangian, ids, plan.smooth_sites, plan.starts_as_given, run.dir, p.folders)
                                                   : kept_cache_dir(plan.tess, run.dir, p.folders, p.ic_roots));
        if (lattice) {
            // the placed lattice is kept in the cache folder: the next zoom reads it instead of the snapshot
            cmd.insert(cmd.end(), {"--tessellation-cache", cache, "--verbose", "2"});
            plan.cache_dir = cache;
            plan.lattice_ids = ids;
            plan.window = window;
            plan.periodic = periodic;
            plan.lagrangian = lagrangian;
        } else {
        std::optional<std::array<int, 3>> part;
        const auto sets = flat ? std::map<std::vector<int>, std::vector<CachedPartition>>{}
                               : cached_partition_sets(cache, plan.tess);
        if (p.server_partitions > 1 && !flat) {      // (not where the server has a run's split of as many, e.g. 4 x 2 x 1)
            const int m = int(std::lround(std::cbrt(double(p.server_partitions))));
            const bool other = !sets.count({m, m, m}) && std::any_of(sets.begin(), sets.end(), [&](const auto& s) {
                return s.first.size() == 3 && int64_t(s.first[0]) * s.first[1] * s.first[2] == p.server_partitions;
            });
            if (m * m * m == p.server_partitions && !other) part = std::array<int, 3>{m, m, m};
        }
        if (!part && !flat) {         // explore_zoom.exact_partition: the cached split with the largest share, then most
            std::optional<std::pair<double, size_t>> best;
            for (const auto& [t, v] : sets) {
                if (t.size() != 3) continue;
                const auto key = std::make_pair(double(v.size()) / double(int64_t(t[0]) * t[1] * t[2]), v.size());
                if (!best || key > *best) best = key, part = std::array<int, 3>{t[0], t[1], t[2]};
            }
            if (!best || best->first < 1) plan.whole_bytes = cached_whole(cache, plan.tess);
            const double free = available_memory_bytes(), needs = double(plan.whole_bytes) * kMemoryBytesPerVertex / kTessBytesPerVertex;
            // (a complete split: only the parts at the region are loaded; one too large for the free memory: PS-DTFE splits it)
            if (free > 0 && needs > free) plan.whole_bytes = 0;
            else if (plan.whole_bytes) part = std::array<int, 3>{1, 1, 1};
        }
        if (!part && !flat && num_or(side, "partition", 0) > 0) {
            const int m = int(num_or(side, "partition", 0));
            part = std::array<int, 3>{m, m, m};
        }
        cmd.insert(cmd.end(), {"--tessellation-cache", cache});
        if (part) cmd.insert(cmd.end(), {"--partition", std::to_string((*part)[0]), std::to_string((*part)[1]), std::to_string((*part)[2])});
        cmd.insert(cmd.end(), {"--verbose", "2"});
        plan.cache_dir = cache;
        plan.partition = part;
        plan.window = window;
        plan.periodic = periodic;
        plan.lagrangian = kw->lagrangian_input;
        }
    } else {
        // the region: the dragged one, its shorter side made a whole number of the square cells, about its centre
        for (int t = 0; t < 2; t++) {
            const int a = z.rest[size_t(t)];
            const double mid = 0.5 * (dragged[size_t(t)][0] + dragged[size_t(t)][1]);
            const double half = 0.5 * double(cells[size_t(t)]) * dx;
            region[size_t(a)] = {mid - half, mid + half};
            (t == 0 ? e0 : e1) = std::array<double, 2>{region[size_t(a)][0], region[size_t(a)][1]};
            grid[size_t(a)] = cells[size_t(t)];
        }
        if (!flat) grid[size_t(axis)] = k;
        cmd.push_back("--grid");
        for (auto v : grid) cmd.push_back(std::to_string(v));
        if (periodic) cmd.push_back("--periodic");
        cmd.insert(cmd.end(), kw->options.begin(), kw->options.end());
        if (std::none_of(kw->options.begin(), kw->options.end(), [](const std::string& v) { return v == "--padding" || v == "--padding-mpc"; }))
            cmd.insert(cmd.end(), {"--padding", "15"});
        cmd.push_back("--region-mpc");
        for (size_t a = 0; a < grid.size(); a++) {
            cmd.push_back(g10(region[a][0]));
            cmd.push_back(g10(region[a][1]));
        }
        const std::string ds = run.scalar_dataset();
        cmd.insert(cmd.end(), {"--field", "density_a", "velocity_a", "gradient_a"});
        if (!ds.empty()) cmd.push_back("scalar_a");
        cmd.push_back("--exact");
        if (!ds.empty()) cmd.insert(cmd.end(), {"--scalar-dataset", ds});
        cmd.insert(cmd.end(), {"--run-mode", "balanced"});
    }
    // the device, pinned so a LAMINA_GPU from the login shell does not decide (runspec.zoom_gpu): PS-DTFE's exact cell
    // averages on the CPU as a grid run's, standard DTFE's the program's pick
    for (char** e = environ; e && *e; e++) {
        const std::string s(*e);
        if (starts_with(s, "CLICOLOR_FORCE=") || starts_with(s, "LAMINA_GPU=") || starts_with(s, "DTFE_GPU=")) continue;
        plan.env.push_back(s);
    }
    plan.env.push_back(std::string("LAMINA_GPU=") + (ps ? "0" : "auto"));
    plan.cmd = cmd;
    plan.ps = ps;
    plan.out_dir = out_dir;
    plan.root = root;
    plan.snapshot = kw->snapshot;
    plan.grid = grid;
    plan.e0 = e0, plan.e1 = e1;
    plan.i0 = i0, plan.k = k;
    return plan;
}

// ------------------------------------------------------------------------------------------------- the run
void ExactRun::kill() {
    cancel = true;
    const int p = pid.load();
    if (p > 0) ::kill(pid_t(p), SIGKILL);
}

ExactStep exact_step(const std::string& line) {
    static const std::regex parts(R"(\[partitions (\d+)/(\d+))"), eta(R"(ETA ~(?:(\d+)h )?(?:(\d+)m )?(\d+)s)");
    const auto has = [&](const char* s) { return line.find(s) != std::string::npos; };
    std::smatch m;
    if (has("never reach the window")) return {"Finding the partitions to read"};
    if (std::regex_search(line, m, parts)) {
        ExactStep s{"Partition " + m[1].str() + " of " + m[2].str(), std::stoi(m[1].str()), std::stoi(m[2].str())};
        if (std::regex_search(line, m, eta)) {
            const auto n = [&](int k) { return m[k].matched ? std::stod(m[k].str()) : 0.0; };
            s.left = 3600 * n(1) + 60 * n(2) + n(3);
            s.text += ", about " + times::duration(*s.left) + " left";
        }
        return s;
    }
    if (starts_with(line, "Lattice cached")) return {has("smooth sheet") ? "Reading the smooth sheet" : "Reading the particles"};
    if (const size_t b = line.find("the smooth sheet: "); b != std::string::npos)
        if (const size_t e = line.find('%', b); e != std::string::npos)
            return {"Solving for the smooth sheet, " + line.substr(b + 18, e + 1 - (b + 18))};
    if (starts_with(line, "Particles deferred") || has("the snapshot is not read")) return {"Reading the tessellation"};
    if (starts_with(line, "PS-DTFE lattice run:")) return {"Cutting the cells"};
    if (const size_t b = line.find("lattice run: "); b != std::string::npos)
        if (const size_t e = line.find('%', b); e != std::string::npos)
            return {"Cutting the cells, " + line.substr(b + 13, e + 1 - (b + 13))};
    if (has("reading the particles after all") || starts_with(line, "Reading") || has("READING INPUT")) return {"Reading the snapshot"};
    if (starts_with(line, "Writing")) return {"Writing"};
    return {};
}

void run_exact(const ExactPlan& plan, ExactRun& run, const std::function<void(const ExactStep&)>& progress) {
    if (plan.cmd.empty()) throw std::runtime_error(plan.note.empty() ? "no command" : plan.note);
    const auto est = exact_zoom_estimate(plan);          // (before the run fills the cache)
    times::Summary said;
    if (!plan.cache_dir.empty()) {
        std::error_code ec;
        fs::create_directories(plan.cache_dir, ec);
    }
    ChildSpec spec;
    spec.argv = plan.cmd;
    spec.env = &plan.env;
    spec.pipe_stdout = true;
    spec.stderr_to_stdout = true;
    Child child(spec);
    run.pid = int(child.pid());
    if (run.cancel) child.signal(SIGKILL);
    static const std::regex ansi("\x1b\\[[0-9;]*m");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> tail;
    std::string said_last, raw;
    while (child.read_line(raw)) {
        std::string line = std::regex_replace(raw, ansi, "");
        line.erase(0, line.find_first_not_of(" \t\r\n"));
        line.erase(line.find_last_not_of(" \t\r\n") + 1);
        if (line.empty()) continue;
        said.read(line);
        tail.push_back(line);
        if (tail.size() > 6) tail.erase(tail.begin());
        const ExactStep now = exact_step(line);
        if (!now.text.empty() && now.text != said_last) {
            said_last = now.text;
            if (progress) progress(now);
        }
    }
    const int rc = child.wait();
    run.pid = -1;
    if (run.cancel) throw std::runtime_error(kCancelled);
    if (rc == -SIGKILL) throw std::runtime_error(fs::path(plan.cmd[0]).filename().generic_string() + " was " + kKilled);
    if (rc != 0) {
        for (const auto& line : tail)
            if (line.find("std::bad_alloc") != std::string::npos || line.find("annot allocate memory") != std::string::npos)
                throw std::runtime_error("Out of memory: zoom a smaller region");
        std::string last;
        for (size_t i = tail.size() > 3 ? tail.size() - 3 : 0; i < tail.size(); i++) last += (last.empty() ? "" : " | ") + tail[i];
        throw std::runtime_error(fs::path(plan.cmd[0]).filename().generic_string() + " failed (exit code " + std::to_string(rc) + "): " + last);
    }
    if (est) {
        times::Timing t = est->work;
        t.engine = said.engine, t.peak_gb = said.peak_gb;
        t.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        times::record(t);
    }
}

// ------------------------------------------------------------------------------------------------- the estimate
namespace {
constexpr double kVerticesPerByte = 6.0e6 / 0.884e9;     // of a cached tessellation
}  // namespace

// Bytes a site of the lattice a run keeps in the cache: the snapshot's own float32 positions and velocities when it is
// read straight onto the sites (io/lattice_sites.cc), else displacements in double
static double lattice_site_bytes(const ExactPlan& plan) {
    if (plan.smooth_sites > 0) return 24.;   // (its displacements and velocities, float32)
    if (!plan.lattice_ids || has_initial_coordinates(plan.snapshot) != std::optional<bool>(false)) return 36.;
    try {
        h5::Id f = h5::open_file(plan.snapshot);
        for (int t = 0; t < 6; t++) {
            const std::string d = "PartType" + std::to_string(t) + "/Coordinates";
            if (h5::exists(f, d) && h5::type_size(h5::type_of(h5::open_dataset(f, d))) > 4) return 36.;
        }
        return 24.;
    } catch (...) {
        return 36.;
    }
}

std::optional<ZoomEstimate> exact_zoom_estimate(const ExactPlan& plan, double ram_bytes) {
    if (plan.snapshot.empty()) return std::nullopt;
    const auto cost = server_cost(plan.snapshot, plan.ps, ram_bytes);
    if (!cost) return std::nullopt;
    const double n_part = double(cost->particles);
    ZoomEstimate e;
    e.particles = cost->particles;
    e.cache_dir = plan.cache_dir;
    e.work.kind = "exact zoom";
    e.work.cells = 1;
    for (const auto n : plan.grid) e.work.cells *= double(n);
    std::string route;                                   // (the way it goes: zooms that go another way take other times)
    if (!plan.ps || plan.grid.size() == 2) {
        e.work.particles = n_part;
        route = (plan.ps ? "ps " : "dtfe ") + std::to_string(plan.grid.size()) + "d";
    } else if (!plan.elements.empty()) {
        // lattice cells: every particle onto its site, then the elements that reach the window cut; an element reaches
        // about 3 spacings beyond the window on each side
        e.lattice = true;
        const double spacing = std::cbrt(plan.box_length[0] * plan.box_length[1] * plan.box_length[2] / std::max(1.0, n_part));
        double share = 1;
        for (size_t a = 0; a < 3; a++) {
            const double len = plan.box_length[a];
            if (len > 0) share *= std::min(1.0, (std::fabs(plan.window[a][1] - plan.window[a][0]) + 6 * spacing) / len);
        }
        // (the smooth sheet, first solved for, has more sites than particles and is cut as fine as the zoom asks:
        // ps_lattice_plan.h latticeCut; a side's cells: the window's edges lie half a cell inside its first and last)
        e.smooth = plan.smooth_sites > 0;
        const double sites = e.smooth ? n_part * std::pow(plan.smooth_sites, 3) : n_part;
        int cut = plan.subdivide;
        if (e.smooth) {
            double cells = 0;
            for (size_t a = 0; a < plan.grid.size() && a < 3; a++)
                if (const double w = std::fabs(plan.window[a][1] - plan.window[a][0]); plan.grid[a] > 1 && w > 0)
                    cells = std::max(cells, double(plan.grid[a] - 1) * plan.box_length[a] / w);
            cut = int(std::clamp(std::ceil(cells / (2.3 * std::cbrt(sites)) - 1e-6), 2.0, 16.0));
        }
        e.lattice_cached = e.read_skipped =
            lattice_cached(plan.cache_dir, plan.snapshot, plan.lagrangian, plan.lattice_ids, plan.smooth_sites, plan.starts_as_given).has_value();
        if (!e.lattice_cached && !plan.cache_dir.empty()) e.new_gb = sites * lattice_site_bytes(plan) / 1e9;
        e.work.particles = e.lattice_cached ? n_part * share : n_part;
        route = plan.elements + " " + std::to_string(cut) + (e.lattice_cached ? ", lattice kept" : ", lattice placed");
        if (e.smooth) route.insert(route.find(", "), ", " + gfmt(plan.smooth_sites) + " sites");
    } else {
        const bool recorded = globals_recorded(plan.cache_dir, plan.snapshot, plan.lagrangian);
        double load_vert = 0, build_vert = 0;
        bool compact = false;                            // (a partition kept as a compact copy alone: mapped, not loaded)
        if (plan.whole_bytes) {
            e.whole = true;
            e.n_load = 1;
            load_vert = double(plan.whole_bytes) * kVerticesPerByte;
        } else if (plan.partition) {
            const auto& t = *plan.partition;
            e.n_total = int64_t(t[0]) * t[1] * t[2];
            const auto sets = cached_partition_sets(plan.cache_dir, plan.tess);
            const auto it = sets.find(std::vector<int>{t[0], t[1], t[2]});
            const std::vector<CachedPartition> none;
            const auto& entries = it == sets.end() ? none : it->second;
            for (const auto& p : entries) {
                double nv = double(p.bytes) * (p.flat ? 1 / kFlatBytesPerVertex : kVerticesPerByte);
                if (!p.occ.empty()) {
                    if (const auto occ = read_occupancy(p.occ)) {
                        if (!p.region.empty() && !occupancy_touches(occ->bits, p.region, p.periodic, plan.window)) {
                            e.n_skip++;
                            continue;
                        }
                        if (occ->vertices) nv = double(occ->vertices);
                    }
                }
                e.n_load++;
                load_vert += nv;
                compact = compact || p.flat;
            }
            e.n_build = std::max<int64_t>(0, e.n_total - int64_t(entries.size()));
            build_vert = double(e.n_build) * n_part / double(e.n_total) * split_copies(cost->particles, t);   // padded
            e.split = true;
        } else {
            e.n_total = e.n_build = 1;
            build_vert = n_part * (cost->split ? kSplitCopies : kWholeCopies);
        }
        e.read_skipped = plan.partition && recorded && e.n_build == 0;   // (the binary never reads the snapshot)
        e.new_gb = build_vert / kVerticesPerByte / 1e9;
        e.work.particles = load_vert + build_vert;
        route = e.n_build ? "builds the tessellation" : compact ? "reads the compact copies" : "loads the tessellation";
        if (!e.n_build && !e.read_skipped) route += ", reads the snapshot";
    }
    e.work.like = route;
    e.time = times::expect(e.work);
    return e;
}

std::string lattice_elements(const OutputSet& o) {
    return o.is_ps() ? lattice_cells(o.sidecar().value_or(json::object{}), o.root).elements : std::string();
}

std::optional<double> exact_zoom_memory_gb(const ExactPlan& plan) {
    if (plan.cmd.empty()) return std::nullopt;
    ChildSpec spec;
    for (size_t i = 0; i < plan.cmd.size(); i++) {
        std::error_code ec;                          // (a folder to be made: the program refuses one that is not there)
        if (plan.cmd[i] == "--tessellation-cache" && i + 1 < plan.cmd.size() && !fs::is_directory(plan.cmd[i + 1], ec)) i++;
        else spec.argv.push_back(plan.cmd[i]);
    }
    spec.argv.insert(spec.argv.end(), {"--auto-tune-report", "--auto-tune-plan"});
    spec.env = &plan.env;
    spec.pipe_stdout = true;
    spec.stderr_devnull = true;
    std::string text, line;
    try {
        Child child(spec);
        while (child.read_line(line)) text += line + "\n";
        child.wait();
    } catch (const std::exception&) {
        return std::nullopt;
    }
    for (const auto& [snap, r] : jobs::parse_reports(text))
        if (const auto* v = r.if_contains("predicted_gb"); v && v->is_double() && v->as_double() > 0) return v->as_double();
    return std::nullopt;
}

static constexpr double kMuchTessellation = 5 * gb::kDisk;

bool Takes::is_long() const { return unmeasured || disk_bytes > kMuchTessellation || (time && time->seconds > 60); }

Takes exact_zoom_takes(const ZoomEstimate& e, int panels) {
    return {e.time, !e.time && e.work.particles > kVerticesPerByte * kMuchTessellation, panels, e.new_gb * gb::kDisk, e.cache_dir,
            std::nullopt};
}

std::string takes_text(const Takes& t, std::optional<double> free_memory_gb) {
    std::string text;
    if (t.time) text = "Time: " + (t.panels > 1 ? std::to_string(t.panels) + " panels, each " : "") + times::about(*t.time) + "\n";
    else if (t.unmeasured) text = "Time: not measured yet\n";
    if (t.disk_bytes >= 0.05 * gb::kDisk) {
        const double free = disk_free_bytes(nearest_folder(t.folder));
        text += "Disk: " + gb::disk(t.disk_bytes) + " in " + t.folder + (std::isfinite(free) ? ", " + gb::disk(free) + " free" : "") + "\n";
        if (free < 1.1 * t.disk_bytes) text += "⚠ Not enough room: change the Tessellation folder in Settings\n";
    }
    if (t.memory_gb && *t.memory_gb > 0)
        text += "Memory: " + gb::memory(*t.memory_gb * gb::kMemory) +
                (free_memory_gb ? ", " + gb::memory(*free_memory_gb * gb::kMemory) + " free" : "") + "\n";
    if (!text.empty()) text.pop_back();
    return text;
}

// ------------------------------------------------------------------------------------------------- the fields
ZoomFields load_exact_fields(const std::string& root, const std::vector<int64_t>& grid, std::optional<double> redshift) {
    ZoomFields f;
    f.dim = int(grid.size());
    f.shape = grid;
    int64_t cells = 1;
    for (auto v : grid) cells *= v;
    for (const auto& fd : fields()) {
        const int nc = ncomp_of(fd.name, f.dim);
        for (const char* prefix : {"a_", ""}) {
            if (f.has(fd.name)) break;
            const std::string path = root + "." + prefix + fd.suffix;
            std::error_code ec;
            if (!fs::is_regular_file(path, ec)) continue;
            const auto size = int64_t(fs::file_size(path, ec));
            const int64_t m = cells * nc;
            if (ec || m == 0 || size % m || (size / m != 4 && size / m != 8)) continue;
            std::ifstream in(path, std::ios::binary);
            std::vector<double> v(static_cast<size_t>(m));
            if (size / m == 4) {
                std::vector<float> t(static_cast<size_t>(m));
                in.read(reinterpret_cast<char*>(t.data()), std::streamsize(m * 4));
                if (!in) continue;
#pragma omp parallel for schedule(static) if (m > (1 << 16))
                for (int64_t i = 0; i < m; i++) v[size_t(i)] = double(t[size_t(i)]);
            } else {
                in.read(reinterpret_cast<char*>(v.data()), std::streamsize(m * 8));
                if (!in) continue;
            }
            if (redshift)
                if (auto e = scale_exp(fd.name)) {
                    const double s = std::pow(1.0 / (1.0 + *redshift), *e);
#pragma omp parallel for schedule(static) if (m > (1 << 16))
                    for (int64_t i = 0; i < m; i++) v[size_t(i)] *= s;
                }
            f.data[fd.name] = std::move(v);
            f.ncomp[fd.name] = nc;
        }
    }
    if (!f.has("density")) throw std::runtime_error("The zoom wrote no density");
    return f;
}

namespace {
// a field's value at a flat cell index; the velocity's is its slab's mean: its 'nc' components in 'd' instead
struct CellValues {
    std::function<double(int64_t)> q;
    const std::vector<double>* d = nullptr;
    int nc = 1;
};
// (nullopt: not in the zoom)
std::optional<CellValues> cell_values(const ZoomFields& f, const std::string& name, const std::string& component) {
    auto data = [&](const char* n) -> const std::vector<double>* {
        auto it = f.data.find(n);
        return it == f.data.end() ? nullptr : &it->second;
    };
    CellValues v;
    std::function<double(int64_t)>& q = v.q;
    const std::vector<double>*& d = v.d;
    int& nc = v.nc;
    if (name == "density" || name == "streams" || name == "scalar") {
        if (!(d = data(name.c_str()))) return std::nullopt;
        q = [d](int64_t i) { return (*d)[size_t(i)]; };
    } else if (name == "caustic" || name == "caustic_class") {
        const std::vector<double>* cls = data("caustic_class");
        const std::vector<double>* flag = cls ? nullptr : data("caustic");
        if (!cls && (!flag || is_class_part(component))) return std::nullopt;
        auto klass = [cls, flag](int64_t i) -> int64_t {
            return cls ? std::llround((*cls)[size_t(i)]) : (std::llround((*flag)[size_t(i)]) > 0 ? 3 : 0);
        };
        if (name == "caustic") q = [klass](int64_t i) { return (klass(i) & 3) == 3 ? 1.0 : 0.0; };
        else if (is_class_part(component)) q = [klass, component](int64_t i) { return class_part(double(klass(i)), component); };
        else q = [klass](int64_t i) { return double(klass(i)); };
    } else if (name == "velocity") {
        if (!(d = data("velocity"))) return std::nullopt;
        nc = f.ncomp.at("velocity");
    } else if (name == "dispersion") {
        if (const auto* t = data("dispersion_tensor")) {
            const int m = f.ncomp.at("dispersion_tensor");
            const int dd = m == 3 ? 2 : 3;
            const std::vector<int> diag = dd == 2 ? std::vector<int>{0, 2} : std::vector<int>{0, 3, 5};
            q = [t, m, diag](int64_t i) {
                double s = 0;
                for (int j : diag) s += (*t)[size_t(i * m + j)];
                return std::max(s, 0.0);
            };
        } else if ((d = data("dispersion"))) {
            q = [d](int64_t i) { return (*d)[size_t(i)]; };
        } else {
            return std::nullopt;
        }
    } else if (name == "dispersion_tensor") {
        const auto* t = data("dispersion_tensor");
        if (!t) return std::nullopt;
        const int m = f.ncomp.at("dispersion_tensor");
        const auto comps = components("dispersion_tensor", m, m == 3 ? 2 : 3);
        const auto it = std::find(comps.begin(), comps.end(), component);
        const int j = it == comps.end() ? 0 : int(it - comps.begin());
        q = [t, m, j](int64_t i) { return (*t)[size_t(i * m + j)]; };
    } else if (name == "gradient" || name == "divergence" || name == "vorticity" || name == "shear") {
        const auto* g = data("gradient");
        if (!g) return std::nullopt;
        const int D = int(std::lround(std::sqrt(double(f.ncomp.at("gradient")))));
        // the grid's [j*D+i] = dv_j/dx_i; G(i, d, j) = dv_j/dx_d
        auto G = [g, D](int64_t i, int dd, int j) { return (*g)[size_t(i * D * D + j * D + dd)]; };
        auto trace = [G, D](int64_t i) {
            double s = 0;
            for (int a = 0; a < D; a++) s += G(i, a, a);
            return s;
        };
        if (name == "divergence") {
            q = trace;
        } else if (name == "gradient") {
            const std::string xyz = std::string("xyz").substr(0, size_t(D));
            if (component.size() == 2 && xyz.find(component[0]) != std::string::npos && xyz.find(component[1]) != std::string::npos) {
                const int j = int(xyz.find(component[0])), dd = int(xyz.find(component[1]));
                q = [G, j, dd](int64_t i) { return G(i, dd, j); };
            } else {
                q = trace;
            }
        } else if (name == "vorticity") {
            if (D == 2) {
                q = [G](int64_t i) { return G(i, 0, 1) - G(i, 1, 0); };
            } else {
                const int c = component == "x" ? 0 : component == "y" ? 1 : component == "z" ? 2 : -1;
                q = [G, c](int64_t i) {
                    const double w[3] = {G(i, 1, 2) - G(i, 2, 1), G(i, 2, 0) - G(i, 0, 2), G(i, 0, 1) - G(i, 1, 0)};
                    return c >= 0 ? w[c] : std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                };
            }
        } else {                                  // the shear: the traceless symmetric part
            std::vector<std::pair<int, int>> pairs;
            for (int a = 0; a < D - 1; a++)
                for (int b = a; b < D; b++) pairs.push_back({a, b});
            int kk = -1;
            if (!component.empty() && std::all_of(component.begin(), component.end(), ::isdigit)) kk = std::stoi(component) - 1;
            std::pair<int, int> ij{0, 0};
            if (kk >= 0 && kk < int(pairs.size())) {
                ij = pairs[size_t(kk)];
            } else {
                static const std::map<std::string, std::pair<int, int>> named{{"xx", {0, 0}}, {"xy", {0, 1}}, {"xz", {0, 2}},
                                                                              {"yy", {1, 1}}, {"yz", {1, 2}}, {"zz", {2, 2}}};
                auto it = named.find(component);
                if (it != named.end()) ij = it->second;
            }
            auto part = [G, trace, D](int64_t i, int a, int b) {
                const double s = 0.5 * (G(i, a, b) + G(i, b, a));
                return a == b ? s - trace(i) / double(D) : s;
            };
            if (component.empty() || component == "magnitude") {
                q = [part, D](int64_t i) {
                    double s = 0;
                    for (int a = 0; a < D; a++)
                        for (int b = 0; b < D; b++) s += part(i, a, b) * part(i, a, b);
                    return std::sqrt(s);
                };
            } else {
                q = [part, ij](int64_t i) { return part(i, ij.first, ij.second); };
            }
        }
    } else {
        return std::nullopt;
    }
    return v;
}
}  // namespace

bool zoom_has_plane(const ZoomFields& f, const std::string& name, const std::string& component) {
    return cell_values(f, name, component).has_value();
}

std::optional<Plane> zoom_plane(const ZoomFields& f, const std::string& name, const std::string& component, int axis,
                                int64_t center) {
    const int dim = f.dim;
    const int ax = dim == 2 ? 2 : axis;
    int r0 = 0, r1 = 1;
    if (dim == 3) {
        r0 = ax == 0 ? 1 : 0;
        r1 = ax == 2 ? 1 : 2;
    }
    const int64_t n0 = f.shape[size_t(r0)], n1 = f.shape[size_t(r1)], k = dim == 3 ? f.shape[size_t(ax)] : 1;
    auto cell = [&](int64_t r, int64_t c, int64_t t) -> int64_t {    // the flat index of plane (r, c), slab cell t
        int64_t x[3] = {0, 0, 0};
        x[r0] = r, x[r1] = c;
        if (dim == 3) x[ax] = t;
        return dim == 3 ? (x[0] * f.shape[1] + x[1]) * f.shape[2] + x[2] : x[0] * f.shape[1] + x[1];
    };
    const auto values = cell_values(f, name, component);
    if (!values) return std::nullopt;
    const std::function<double(int64_t)>& q = values->q;
    const std::vector<double>* d = values->d;
    const int nc = values->nc;
    Plane out = make_plane(n0, n1);
    const bool single = !average_why_not(name).empty() || k == 1;
    const int64_t mid = std::min(std::max<int64_t>(0, center), k - 1);
    if (name == "velocity") {
        const auto rho_at = f.data.find("density");
        const std::vector<double>* rho = rho_at == f.data.end() ? nullptr : &rho_at->second;
        const int ci = component == "x" ? 0 : component == "y" ? 1 : component == "z" ? 2 : -1;
#pragma omp parallel for schedule(static) if (n0 * n1 * k > (1 << 16))
        for (int64_t r = 0; r < n0; r++)
            for (int64_t c = 0; c < n1; c++) {
                double v[3] = {0, 0, 0}, plain[3] = {0, 0, 0}, w = 0;
                for (int64_t t = 0; t < k; t++) {
                    const int64_t i = cell(r, c, t);
                    const double w0 = rho ? (*rho)[size_t(i)] : 1.0;
                    const double wt = std::isfinite(w0) && w0 > 0 ? w0 : 0.0;     // no negative mass
                    for (int a = 0; a < nc && a < 3; a++) {
                        v[a] += wt * (*d)[size_t(i * nc + a)];
                        plain[a] += (*d)[size_t(i * nc + a)];
                    }
                    w += wt;
                }
                for (int a = 0; a < 3; a++) v[a] = k == 1 ? plain[a] : w > 0 ? v[a] / w : plain[a] / double(k);   // (one cell: its own value, not rho v / rho)
                out.v[size_t(r * n1 + c)] = ci >= 0 && ci < nc ? v[ci] : std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            }
        return out;
    }
#pragma omp parallel for schedule(static) if (n0 * n1 * k > (1 << 16))
    for (int64_t r = 0; r < n0; r++)
        for (int64_t c = 0; c < n1; c++) {
            if (single) {
                out.v[size_t(r * n1 + c)] = q(cell(r, c, mid));
                continue;
            }
            double s = 0;
            for (int64_t t = 0; t < k; t++) s += q(cell(r, c, t));
            out.v[size_t(r * n1 + c)] = s / double(k);
        }
    return out;
}

}  // namespace lamina::explore
