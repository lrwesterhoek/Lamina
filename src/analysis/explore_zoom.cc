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
#include <thread>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "explore_slice.h"
#include "h5util.h"
#include "jobs.h"
#include "proc.h"
#include "tess_cache.h"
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
std::string lower(std::string s) {
    for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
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
// a run's lattice cells: its sidecar's 'elements', 'subdivide', 'lattice_sites' (a Grids-tab run), else the program
// call at the top of its run log ('RUNNING: ... --ps-elements X ...', a run started elsewhere); elements '' = Delaunay
struct LatticeCells {
    std::string elements, sites = "positions";
    std::string tiles;              // '--ps-lattice-tiles' as given ('' = plain ID order, 'auto' = sites 'ids_auto')
    int subdivide = 2;
};
LatticeCells lattice_cells(const json::object& side, const std::string& root) {
    LatticeCells c;
    if (get(side, "elements")) {
        c.elements = str_of(side, "elements");
        if (const std::string s = str_of(side, "lattice_sites"); !s.empty()) c.sites = s;
        if (const double t = num_or(side, "lattice_tiles", 0); t > 1) c.tiles = std::to_string(int64_t(t));
        if (c.sites == "ids_auto") c.tiles = "auto";
        c.subdivide = int(num_or(side, "subdivide", 2));
    } else {
        std::ifstream in(root + ".runlog");
        std::string line;
        for (int k = 0; k < 400 && std::getline(in, line); k++) {
            const size_t at = line.find("RUNNING:");
            if (at == std::string::npos) continue;
            std::smatch m;
            static const std::regex el(R"(\s--ps-elements\s+(\S+))"), sub(R"(\s--ps-subdivide\s+(\d+))"),
                ids(R"(\s--ps-lattice-ids(\s|$))"), tiles(R"(\s--ps-lattice-tiles\s+(\S+))");
            if (std::regex_search(line, m, el)) c.elements = m[1].str();
            if (std::regex_search(line, m, sub)) c.subdivide = std::stoi(m[1].str());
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
        h5::quiet();
        h5::Id f = h5::open_file(snapshot);
        bool found = false;
        for (int t = 0; t < 6 && !found; t++) {
            const std::string g = "PartType" + std::to_string(t);
            if (h5::is_group(f, g) && h5::exists(f, g + "/InitialCoordinates")) found = true;
        }
        return found;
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
    kw.phase_space = run.estimator_label() == "PS-DTFE";
    kw.periodic = true;
    if (kw.phase_space) {
        const std::string f = !ics.empty() ? ics : find_ics(fs::path(combined).parent_path().parent_path().generic_string(), ic_roots);
        if (!f.empty()) kw.lagrangian_input = f;
    }
    return kw;
}

std::string ics_problem(const std::optional<ServerSettings>& kw, const std::string& sim) {
    if (!kw || !kw->phase_space) return "";
    if (!kw->lagrangian_input.empty())
        return file_ok(kw->lagrangian_input) ? ""
                                              : "the initial conditions " + kw->lagrangian_input +
                                                    " are not there (a disk not mounted?): choose them with ICs…";
    const std::string ext = lower(fs::path(kw->snapshot).extension().generic_string());
    if ((ext != ".hdf5" && ext != ".h5" && ext != ".hdf") || has_initial_coordinates(kw->snapshot) != std::optional<bool>(false))
        return "";
    return "no initial conditions found" + (sim.empty() ? std::string() : " for " + sim) + ": PS-DTFE needs " + kIcFile +
           " (not beside the snapshot folder, nor on the scratch disk or another mounted disk): choose it with ICs…";
}

bool zoom_mean_field(const OutputSet& o) {
    if (o.face_gradient()) return true;
    if (o.derived_fields().empty()) return false;
    for (const char* n : {"gradient", "divergence", "vorticity", "shear"})
        if (o.has(n)) return false;
    return true;
}

std::string default_cache_dir(const std::string& near, const std::vector<std::string>& scratch) {
    auto room = [](const std::string& d) {
        if (!dir_ok(d)) return false;
        if (canonical_path(d).find("Mobile Documents") != std::string::npos) return false;     // iCloud Drive
        return access(d.c_str(), W_OK) == 0;
    };
    for (const auto& s : scratch)
        if (s.find_first_not_of(" \t") != std::string::npos && room(expand(s))) return expand(s) + "/.dtfe-tessellation-cache";
    if (near.find_first_not_of(" \t") != std::string::npos && room(near)) return near + "/.dtfe-tessellation-cache";
    return jobs::local_cache_dir() + "/tessellations";     // the old ~/Library/Caches/DTFE while it exists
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
    return std::min(std::max<int64_t>(0, z.index - (k - 1) / 2), o.n - k);
}

ExactPlan exact_zoom_plan(const OutputSet& o, const ZoomRegion& z, const PlanOptions& p) {
    ExactPlan plan;
    const OutputSet& run = o.parent ? *o.parent : o;
    const auto kw = server_settings(run, p.snapshot, p.ics, p.ic_roots);
    if (!kw) {
        plan.note = "no snapshot known for this output (its input file is not beside it)";
        return plan;
    }
    const auto side = run.sidecar().value_or(json::object{});
    // a run on lattice cells: the zoom cuts the same cells again (sites from the IDs need no initial positions)
    const LatticeCells cells0 = lattice_cells(side, run.root);
    const std::string &elements = cells0.elements, &sites = cells0.sites, &tiles = cells0.tiles;
    const bool lattice = kw->phase_space && !elements.empty();
    if (const std::string why = lattice && sites == "ids" ? "" : ics_problem(kw, run.sim); !why.empty()) {
        plan.note = why;
        return plan;
    }
    if (!o.box) {
        plan.note = "this output's box is unknown, so the region cannot be placed";
        return plan;
    }
    const bool ps = kw->phase_space, periodic = kw->periodic;
    const std::string prec0 = str_of(side, "precision");
    const std::string precision = prec0 == "single" || prec0 == "double" ? prec0 : "single";
    const bool flat = o.dim == 2;
    const std::string binary = (fs::path(p.repo) / jobs::binary_name(ps ? "ps" : "dtfe", precision, o.dim)).generic_string();
    if (!file_ok(binary)) {
        plan.note = fs::path(binary).filename().generic_string() + " is not built";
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
        plan.note = "the dragged region has no extent";
        return plan;
    }
    std::array<std::array<double, 2>, 3> region{};
    if (!flat) region[size_t(axis)] = {lo[size_t(axis)] + double(i0) * cell, lo[size_t(axis)] + double(i0 + k) * cell};
    const std::array<std::array<double, 2>, 2> dragged{{{std::min(z.a0[0], z.a0[1]), std::max(z.a0[0], z.a0[1])},
                                                         {std::min(z.a1[0], z.a1[1]), std::max(z.a1[0], z.a1[1])}}};
    std::vector<int64_t> grid(flat ? 2 : 3, 1);
    std::string out_dir;
    if (p.make_dir) {
        std::string tmpl = (fs::temp_directory_path() / (std::string(kZoomDirPrefix) + "XXXXXX")).generic_string();
        if (!mkdtemp(tmpl.data())) throw std::runtime_error("cannot make a folder for the zoom's run");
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
            window[size_t(axis)] = {lo[size_t(axis)] + (double(i0) + 0.25) * cell, lo[size_t(axis)] + (double(i0 + k) - 0.25) * cell};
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
            // the run's own cells and cut; each sub-tetrahedron's own gradient (as the run's), no tessellation
            cmd.insert(cmd.end(), {"--ps-elements", elements});
            const int sub = cells0.subdivide;
            if (sub != 2) cmd.insert(cmd.end(), {"--ps-subdivide", std::to_string(sub)});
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
        const std::string cache = expand(p.cache_dir.find_first_not_of(" \t") != std::string::npos ? p.cache_dir
                                                                                                  : default_cache_dir(run.dir, p.scratch));
        if (lattice) {
            // the placed lattice is kept in the cache folder: the next zoom reads it instead of the snapshot
            cmd.insert(cmd.end(), {"--tessellation-cache", cache, "--verbose", "2"});
            plan.cache_dir = cache;
            plan.lattice_ids = sites == "ids" || sites == "ids_auto";
            plan.window = window;
            plan.periodic = periodic;
            plan.lagrangian = read_ics ? kw->lagrangian_input : "";
            plan.real_bytes = precision == "double" ? 8 : 4;
        } else {
        std::optional<std::array<int, 3>> part;
        if (p.server_partitions > 1 && !flat) {
            const int m = int(std::lround(std::cbrt(double(p.server_partitions))));
            if (m * m * m == p.server_partitions) part = std::array<int, 3>{m, m, m};
        }
        if (!part && !flat) {         // explore_zoom.exact_partition: the cached split with the largest share, then most
            const auto sets = cached_partition_sets(cache, kw->snapshot, kw->lagrangian_input, periodic,
                                                    precision == "double" ? 8 : 4);
            std::optional<std::pair<double, size_t>> best;
            for (const auto& [t, v] : sets) {
                if (t.size() != 3) continue;
                const auto key = std::make_pair(double(v.size()) / double(int64_t(t[0]) * t[1] * t[2]), v.size());
                if (!best || key > *best) best = key, part = std::array<int, 3>{t[0], t[1], t[2]};
            }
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
        plan.real_bytes = precision == "double" ? 8 : 4;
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
    // averages on the favor's default device (Accuracy: the CPU), standard DTFE's the program's pick
    for (char** e = environ; e && *e; e++) {
        const std::string s(*e);
        if (starts_with(s, "CLICOLOR_FORCE=") || starts_with(s, "LAMINA_GPU=") || starts_with(s, "DTFE_GPU=")) continue;
        plan.env.push_back(s);
    }
    plan.env.push_back(std::string("LAMINA_GPU=") + (ps && std::string(jobs::kFavorDefault) == "accuracy" ? "0" : "auto"));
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

std::string exact_phase(const std::string& line, std::string& skipped) {
    static const std::regex never(R"((\d+) of (\d+) partitions never reach)"), parts(R"(\[partitions (\d+)/(\d+))"),
        eta(R"(ETA ~(.+)$)");
    std::smatch m;
    if (line.find("never reach the window") != std::string::npos) {
        if (std::regex_search(line, m, never)) skipped = ", " + m[1].str() + " of " + m[2].str() + " partitions skipped";
        return "finding the partitions that reach the region" + skipped;
    }
    if (line.find("[partitions") != std::string::npos) {
        if (std::regex_search(line, m, parts)) {
            std::string s = "partition " + m[1].str() + " of " + m[2].str() + skipped;
            std::smatch e;
            if (std::regex_search(line, e, eta)) {
                std::string left = e[1].str();
                left.erase(0, left.find_first_not_of(" \t"));
                left.erase(left.find_last_not_of(" \t") + 1);
                s += ", about " + left + " left";
            }
            return s;
        }
    }
    if (starts_with(line, "Lattice cached")) return "reading the placed lattice from the cache";
    if (line.find("the snapshot is not read") != std::string::npos)
        return "every partition it needs is cached: the snapshot is not read" + skipped;
    if (starts_with(line, "PS-DTFE lattice run:")) return "cutting the curved cells that reach the region";
    if (line.find("lattice run: ") != std::string::npos && line.find("% (slab") != std::string::npos) {
        const size_t b = line.find("lattice run: ") + 13, e = line.find(" (slab");
        return "cutting the curved cells: " + line.substr(b, e - b);
    }
    if (line.find("reading the particles after all") != std::string::npos)
        return "reading the snapshot (a partition it needs is not cached)";
    if (starts_with(line, "Particles deferred")) return "checking the tessellation cache";
    if (starts_with(line, "Reading") || line.find("READING INPUT") != std::string::npos) return "reading the snapshot";
    if (starts_with(line, "Writing")) return "writing the region";
    return "";
}

void run_exact(const ExactPlan& plan, ExactRun& run, const std::function<void(const std::string&)>& progress) {
    if (plan.cmd.empty()) throw std::runtime_error(plan.note.empty() ? "no command" : plan.note);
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
    std::string status = "starting", skipped, raw;
    while (child.read_line(raw)) {
        std::string line = std::regex_replace(raw, ansi, "");
        line.erase(0, line.find_first_not_of(" \t\r\n"));
        line.erase(line.find_last_not_of(" \t\r\n") + 1);
        if (line.empty()) continue;
        tail.push_back(line);
        if (tail.size() > 6) tail.erase(tail.begin());
        const std::string now = exact_phase(line, skipped);
        if (!now.empty() && now != status) {
            status = now;
            const auto s = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count();
            if (progress) progress(status + " (" + std::to_string(s) + " s)");
        }
    }
    const int rc = child.wait();
    run.pid = -1;
    if (run.cancel) throw std::runtime_error("cancelled");
    if (rc != 0) {
        std::string last;
        for (size_t i = tail.size() > 3 ? tail.size() - 3 : 0; i < tail.size(); i++) last += (last.empty() ? "" : " | ") + tail[i];
        throw std::runtime_error(fs::path(plan.cmd[0]).filename().generic_string() + " failed (" + std::to_string(rc) + "): " + last);
    }
}

// ------------------------------------------------------------------------------------------------- the estimate
namespace {
constexpr double kEstReadBps = 3.8e8, kEstSelectSPerParticle = 3.2e-8, kEstLoadBps = 1.05e8 * 1.68,
                 kEstDepositSPerVertex = 2.7e-7, kEstBuildSPerVertex = 3.7e-6, kEstSaveBps = 1.5e8,
                 kEstVerticesPerByte = 6.0e6 / 0.884e9;
// lattice cells (ps_lattice_run.cc), core-seconds a particle: placing it on its site and the elements' spans; the
// spans alone (the lattice read from the cache); cutting an element's particle share at 2 sub-cubes per spacing with
// the zoom's fields (time grows as the cube of the cut). The snapshot (with IDs, maybe initial conditions) read, the
// kept lattice read and written, at these rates. Measured on CAMELS 512^3 on a Mac (20-21 Dec): 7.5 GB read in about
// 7-10 s, placing 1.4 s on 6 threads, 0.3 s to cut a 5 x 5 Mpc/h slice and 35-46 s a 12.5 Mpc/h cube, the 4.8 GB
// lattice written in about 4 s and read back in 1 s (just written: from memory); the spans 2e-8 core-s on the cloud.
constexpr double kEstLatticeSPerParticle = 6e-8, kEstLatticeSpanSPerParticle = 2e-8, kEstLatticeCutSPerParticle = 9e-5,
                 kEstLatticeReadBps = 7e8, kEstLatticeCacheBps = 3e9, kEstLatticeWriteBps = 1.2e9;

// the threads a '--run-mode balanced' run takes (run_mode.h runModeCoreBudget): the performance cores less a quarter
int balanced_threads() {
    int n0 = usable_threads();
    int base = n0;
#ifdef __APPLE__
    int perf = 0;
    size_t sz = sizeof(perf);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &perf, &sz, nullptr, 0) == 0 && perf > 0) base = std::min(n0, perf);
#endif
    return std::max(1, base - std::clamp(int(std::lround(base / 4.0)), 1, 4));
}

std::string commas(int64_t v) {
    std::string d = std::to_string(v < 0 ? -v : v), out;
    for (size_t i = 0; i < d.size(); i++) {
        if (i && (d.size() - i) % 3 == 0) out += ',';
        out += d[i];
    }
    return (v < 0 ? "-" : "") + out;
}
}  // namespace

std::string fmt_duration(double sec) {
    sec = std::max(0.0, sec);
    char b[64];
    if (sec < 90) std::snprintf(b, sizeof b, "%d s", std::max(1, int(std::nearbyint(sec / 5.0)) * 5));
    else if (sec < 5400) std::snprintf(b, sizeof b, "%d min", int(std::nearbyint(sec / 60.0)));
    else std::snprintf(b, sizeof b, "%.1f h", sec / 3600.0);
    return b;
}

// Bytes a site of the lattice a run keeps in the cache: the snapshot's own float32 positions and velocities when it is
// read straight onto the sites (io/lattice_sites.cc), else displacements in double
static double lattice_site_bytes(const ExactPlan& plan) {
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
    if (!plan.ps || plan.snapshot.empty() || plan.grid.size() == 2) return std::nullopt;
    const auto cost = server_cost(plan.snapshot, true, ram_bytes);
    if (!cost) return std::nullopt;
    const double n_part = double(cost->particles);
    double size = 0;
    for (const std::string& f : {plan.snapshot, plan.lagrangian}) {
        std::error_code ec;
        if (!f.empty()) {
            const auto b = fs::file_size(f, ec);
            if (!ec) size += double(b);
        }
    }
    double read_s = size / kEstReadBps;
    if (!plan.elements.empty()) {
        // lattice cells: every particle onto its site, then the elements that reach the window cut (measured on a
        // toy N-body box: ~1.6e-4 core-s a particle at 2 sub-cubes per spacing, with the dispersion's moments);
        // an element reaches about 3 spacings beyond the window on each side
        ZoomEstimate e;
        e.particles = cost->particles;
        e.lattice = true;
        const double spacing = std::cbrt(plan.box_length[0] * plan.box_length[1] * plan.box_length[2] / std::max(1.0, n_part));
        double share = 1;
        for (size_t a = 0; a < 3; a++) {
            const double len = plan.box_length[a];
            if (len > 0) share *= std::min(1.0, (std::fabs(plan.window[a][1] - plan.window[a][0]) + 6 * spacing) / len);
        }
        const double m = double(std::max(1, plan.subdivide)) / 2.0;
        const double threads = balanced_threads();
        const double cut = n_part * share * kEstLatticeCutSPerParticle * m * m * m / threads;
        e.cache_dir = plan.cache_dir;
        if (const auto kept = lattice_cached(plan.cache_dir, plan.snapshot, plan.lagrangian, plan.lattice_ids)) {
            e.lattice_cached = e.read_skipped = true;
            e.lattice_gb = double(*kept) / 1e9;
            e.seconds = double(*kept) / kEstLatticeCacheBps + n_part * kEstLatticeSpanSPerParticle / threads + cut;
        } else {
            e.lattice_gb = n_part * lattice_site_bytes(plan) / 1e9;
            e.new_gb = plan.cache_dir.empty() ? 0 : e.lattice_gb;
            e.seconds = size / kEstLatticeReadBps + n_part * kEstLatticeSPerParticle / threads + cut +
                        (plan.cache_dir.empty() ? 0 : e.lattice_gb * 1e9 / kEstLatticeWriteBps);
        }
        return e;
    }
    const bool recorded = globals_recorded(plan.cache_dir, plan.snapshot, plan.lagrangian);
    ZoomEstimate e;
    e.particles = cost->particles;
    e.cache_dir = plan.cache_dir;
    double load_s = 0, dep_vert = 0, build_vert = 0;
    if (plan.partition) {
        const auto& t = *plan.partition;
        e.n_total = int64_t(t[0]) * t[1] * t[2];
        const auto sets = cached_partition_sets(plan.cache_dir, plan.snapshot, plan.lagrangian, plan.periodic,
                                                plan.real_bytes);
        const auto it = sets.find(std::vector<int>{t[0], t[1], t[2]});
        const std::vector<CachedPartition> none;
        const auto& entries = it == sets.end() ? none : it->second;
        for (const auto& p : entries) {
            double nv = double(p.bytes) * kEstVerticesPerByte;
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
            load_s += double(p.bytes) / kEstLoadBps;
            dep_vert += nv;
        }
        e.n_build = std::max<int64_t>(0, e.n_total - int64_t(entries.size()));
        build_vert = double(e.n_build) * n_part / double(e.n_total) * split_copies(cost->particles, t);   // padded
        e.split = true;
    } else {
        e.n_total = e.n_build = 1;
        build_vert = n_part * (cost->split ? kSplitCopies : kWholeCopies);
    }
    e.read_skipped = plan.partition && recorded && e.n_build == 0;
    if (e.read_skipped) read_s = 0;                    // the binary never reads the snapshot
    const double work = double(e.n_build) * n_part * kEstSelectSPerParticle + load_s +
                        (dep_vert + build_vert) * kEstDepositSPerVertex + build_vert * kEstBuildSPerVertex +
                        build_vert / kEstVerticesPerByte / kEstSaveBps;
    e.seconds = read_s + work / kEstConcurrency;
    e.new_gb = build_vert / kEstVerticesPerByte / 1e9;
    return e;
}

std::string exact_confirm_text(const ZoomEstimate& e, int count) {
    const std::string each = count > 1 ? " each" : "";
    if (e.lattice) {
        char gb[32];
        std::snprintf(gb, sizeof gb, "%.1f GB", e.lattice_gb);
        std::string head;
        if (e.lattice_cached)
            head = count > 1
                ? "This nested zoom evaluates " + std::to_string(count) + " squares exactly: PS-DTFE reads the placed "
                  "lattice of the snapshot's " + commas(e.particles) + " particles from the cache once per square and "
                  "cuts only the curved cells that reach it."
                : "This exact zoom reads the placed lattice of the snapshot's " + commas(e.particles) + " particles "
                  "from the cache and cuts only the curved cells that reach the region.";
        else
            head = (count > 1
                ? "This nested zoom evaluates " + std::to_string(count) + " squares exactly: PS-DTFE places the whole "
                  "snapshot's particles (" + commas(e.particles) + ") on their lattice and cuts only the curved cells "
                  "that reach each square."
                : "This exact zoom places the whole snapshot's particles (" + commas(e.particles) + ") on their lattice "
                  "again and cuts only the curved cells that reach the region.") +
                (e.new_gb > 0 ? " The placed lattice is kept in the cache (" + std::string(gb) + "), so later zooms "
                                "of this snapshot skip reading it." : std::string());
        std::string lines = head + "\n\nEstimated time: about " + fmt_duration(e.seconds) + each +
                            (count > 1 && !e.lattice_cached && e.new_gb > 0 ? " (the squares after the first: less)" : "") +
                            ". No tessellation is needed.";
        if (!e.cache_dir.empty()) lines += "\n\nCache folder: " + e.cache_dir;
        return lines + "\n\nContinue?";
    }
    char b[512];
    std::string head;
    if (count > 1)
        head = "This nested zoom evaluates " + std::to_string(count) + " squares exactly: PS-DTFE runs over the whole "
               "snapshot again (" + commas(e.particles) + " particles) once per square, one after the other, and "
               "deposits only into it.";
    else
        head = "This exact zoom runs PS-DTFE over the whole snapshot again (" + commas(e.particles) +
               " particles) and deposits only into the region.";
    std::vector<std::string> lines{head, "",
                                   "Estimated time: about " + fmt_duration(e.seconds) + each + ", if the program can "
                                   "work on " + std::to_string(kEstConcurrency) + " partitions at a time (it decides "
                                   "from the free memory: fewer while a large snapshot's tessellation is loaded, so "
                                   "then it takes longer).", ""};
    if (e.split) {
        const int64_t reach = e.n_total - e.n_skip;
        lines.push_back("  " + std::to_string(reach) + " of " + std::to_string(e.n_total) +
                        " partitions reach the region; the other " + std::to_string(e.n_skip) + " are skipped.");
        if (e.n_load)
            lines.push_back("  " + std::to_string(e.n_load) + " are loaded from the tessellation cache" +
                            (e.read_skipped ? ", and the snapshot itself is not read (its particle totals are "
                                              "recorded there)."
                                            : "."));
        if (e.n_build) {
            std::snprintf(b, sizeof b, "%.0f", e.new_gb);
            lines.push_back("  " + std::to_string(e.n_build) + " have to be built first, and are kept in the cache "
                            "(about " + b + " GB more) for later zooms and point values.");
        }
    } else {
        std::snprintf(b, sizeof b, "%.0f", e.new_gb);
        lines.push_back(std::string("  No tessellation of this snapshot is cached yet: the run builds it (about ") + b +
                        " GB, kept for later zooms and point values).");
    }
    if (e.n_build) {
        lines.push_back("");
        lines.push_back("Build tessellation (Zoom tab, Source) builds it once; after that an exact zoom only loads the "
                        "partitions that reach the region.");
    }
    lines.push_back("");
    lines.push_back("Tessellation folder: " + e.cache_dir);
    lines.push_back("");
    lines.push_back("Continue?");
    std::string out;
    for (size_t i = 0; i < lines.size(); i++) out += (i ? "\n" : "") + lines[i];
    return out;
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
                std::copy(t.begin(), t.end(), v.begin());
            } else {
                in.read(reinterpret_cast<char*>(v.data()), std::streamsize(m * 8));
                if (!in) continue;
            }
            if (redshift)
                if (auto e = scale_exp(fd.name)) {
                    const double s = std::pow(1.0 / (1.0 + *redshift), *e);
                    for (auto& x : v) x *= s;
                }
            f.data[fd.name] = std::move(v);
            f.ncomp[fd.name] = nc;
        }
    }
    if (!f.has("density")) throw std::runtime_error("the exact zoom wrote no density grid");
    return f;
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
    auto data = [&](const char* n) -> const std::vector<double>* {
        auto it = f.data.find(n);
        return it == f.data.end() ? nullptr : &it->second;
    };
    // the per-cell value of the field (nullopt: not in the zoom)
    std::function<double(int64_t)> q;
    const std::vector<double>* d = nullptr;
    int nc = 1;
    if (name == "density" || name == "streams" || name == "scalar") {
        if (!(d = data(name.c_str()))) return std::nullopt;
        q = [d](int64_t i) { return (*d)[size_t(i)]; };
    } else if (name == "caustic" || name == "caustic_class") {
        const std::vector<double>* cls = data("caustic_class");
        const std::vector<double>* flag = cls ? nullptr : data("caustic");
        if (!cls && !flag) return std::nullopt;
        auto klass = [cls, flag](int64_t i) -> int64_t {
            return cls ? std::llround((*cls)[size_t(i)]) : (std::llround((*flag)[size_t(i)]) > 0 ? 3 : 0);
        };
        if (name == "caustic") q = [klass](int64_t i) { return (klass(i) & 3) == 3 ? 1.0 : 0.0; };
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
            q = [G, trace, ij, D](int64_t i) {
                double s = 0.5 * (G(i, ij.first, ij.second) + G(i, ij.second, ij.first));
                if (ij.first == ij.second) s -= trace(i) / double(D);
                return s;
            };
        }
    } else {
        return std::nullopt;
    }
    Plane out = make_plane(n0, n1);
    const bool single = !average_why_not(name, component).empty() || k == 1;
    const int64_t mid = std::min(std::max<int64_t>(0, center), k - 1);
    if (name == "velocity") {
        const auto* rho = data("density");
        const int ci = component == "x" ? 0 : component == "y" ? 1 : component == "z" ? 2 : -1;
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
