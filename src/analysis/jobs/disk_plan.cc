// lamina diskplan and the drivers' disk preflight (disk_plan.h).
#include "disk_plan.h"

#include "../../posix_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>

#include "../../field_table.h"
#include "../grids/bricks.h"
#include "../explore/explore_zoom.h"
#include "../base/h5util.h"
#include "preset_needs.h"
#include "../base/proc.h"
#include "../grids/tess_cache.h"
#include "../grids/tng_columns.h"
#include "../base/util.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

// one 'OUTPUT-PLAN' line of the binary (src/output_plan.h)
struct BinaryFile {
    std::string suffix, why;
    int64_t bytes = 0, cells = 0;
    int values = 0;
    bool sure = true;
};

// The binary's answer: its files and the route of its velocity gradient; false (and 'error') when the answer holds no
// complete plan.
bool read_binary_plan(const std::string& text, std::vector<BinaryFile>& files, std::string& gradient, std::string& error) {
    std::istringstream in(text);
    std::string line;
    bool total = false;
    int64_t total_bytes = -1, total_files = -1, sum = 0;
    while (std::getline(in, line)) {
        if (starts_with(line, "OUTPUT-PLAN ")) {
            std::istringstream w(line.substr(12));
            BinaryFile f;
            std::string how;
            if (!(w >> f.bytes >> f.suffix >> f.values >> f.cells >> how) || (how != "sure" && how != "maybe") ||
                f.suffix.empty() || f.suffix[0] != '.') {
                error = "the program's plan line '" + line + "' does not read";
                return false;
            }
            f.sure = how == "sure";
            std::getline(w, f.why);
            if (!f.why.empty() && f.why[0] == ' ') f.why.erase(0, 1);
            sum += f.bytes;
            files.push_back(f);
        } else if (starts_with(line, "OUTPUT-PLAN-ROUTE ")) {
            std::istringstream(line.substr(18)) >> gradient >> gradient;   // ('velocity-gradient face')
        } else if (starts_with(line, "OUTPUT-PLAN-TOTAL ")) {
            std::istringstream w(line.substr(18));
            total = bool(w >> total_bytes >> total_files);
        }
    }
    if (!total) {
        error = "the program listed no outputs ('--list-outputs')";
        return false;
    }
    if (total_bytes != sum || total_files != int64_t(files.size())) {
        error = "the program's plan does not add up";
        return false;
    }
    return true;
}

// the file system a folder lies on, and the folder to name it by: its nearest existing ancestor
std::pair<dev_t, std::string> filesystem_of(const std::string& dir) {
    fs::path p = dir.empty() ? fs::path(".") : fs::path(dir);
    for (int i = 0; i < 256; ++i) {
        struct stat st {};
        if (::stat(p.generic_string().c_str(), &st) == 0) return {st.st_dev, p.generic_string()};
        if (!p.has_parent_path() || p.parent_path() == p) break;
        p = p.parent_path();
    }
    return {0, p.generic_string()};
}

int ncomp_of(const std::string& name) {
    for (const auto& [f, k] : mean_field_defaults())
        if (f == name) return k;
    const ExtraField* x = extra_field(name);
    return x ? x->ncomp : 1;
}

}  // namespace

std::vector<DiskPlan::Need> DiskPlan::needs() const {
    std::vector<Need> out;
    std::vector<dev_t> devs;
    for (const auto& f : files) {
        if (starts_with(f.step, "bricks") || f.step == "tessellation" || explore::needs::has("all", f.step)) continue;
        const auto [dev, dir] = filesystem_of(fs::path(f.path).parent_path().generic_string());
        size_t k = 0;
        while (k < devs.size() && devs[k] != dev) ++k;
        if (k == devs.size()) {
            devs.push_back(dev);
            Need nd;
            nd.dir = dir;
            out.push_back(nd);
        }
        Need& nd = out[k];
        nd.bytes += f.bytes;
        if (f.step == "run") nd.run += f.bytes;
        else if (f.step == "meanfield" || f.step == "meanfield-extra") nd.meanfield += f.bytes;
        else if (f.step == "meanfield-stage") nd.stage += f.bytes;
        else nd.coarse += f.bytes;
    }
    return out;
}

DiskPlan disk_plan(const std::vector<std::string>& run_cmd, const AfterSteps& after, double timeout) {
    DiskPlan plan;
    if (run_cmd.size() < 3) {
        plan.error = "the run's command names no output";
        return plan;
    }
    std::vector<std::string> argv = run_cmd;
    argv.push_back("--list-outputs");
    const auto text = run_capture(argv, timeout);
    if (!text) {
        plan.error = "'" + run_cmd[0] + " ... --list-outputs' failed";
        return plan;
    }
    std::vector<BinaryFile> bin;
    if (!read_binary_plan(*text, bin, plan.gradient, plan.error)) return plan;
    const std::string root = run_cmd[2];
    for (const auto& b : bin) plan.files.push_back({root + b.suffix, b.bytes, b.sure, "run", b.why});
    auto find = [&](const std::string& sfx) -> const BinaryFile* {
        for (const auto& b : bin)
            if (b.suffix == sfx) return &b;
        return nullptr;
    };

    // 'lamina meanfield' (tool_meanfield_write.cc write_output) on what the run leaves: those of the default four that
    // are asked for less those a face-gradient run wrote itself, the extras; from the '_a' velocity, in its precision
    std::vector<std::string> extras;
    try {
        extras = extra_fields_of(after.meanfield_extra);
    } catch (const std::exception&) {   // (the drivers refuse an unknown name before any run)
    }
    const bool ps = find(".a_streams") || find(".streams");
    const std::vector<std::string> wanted = ps ? after.meanfield : std::vector<std::string>{};
    std::vector<std::string> run_wrote;
    if (plan.gradient == "face")
        for (const auto& nm : wanted)
            if (const FieldInfo* fi = field_info(nm); fi && find(".a_" + fi->suffix)) run_wrote.push_back(nm);
    const BinaryFile* vel = find(".a_vel");
    const BinaryFile* den = find(".a_den");
    // the extras the run deposits itself ('momentum_a', 'densityGradient_a': lamina run adds them for MEAN_FIELD_EXTRA,
    // and the run's own list holds them where it makes them): meanfield keeps those, so they count once, as the run's
    if (vel) {
        const auto paths = mean_field_paths(root + ".a_vel");
        std::vector<std::string> kept;
        for (const auto& x : extras) {
            const auto it = paths.find(x);
            const std::string name = it == paths.end() ? "" : fs::path(it->second).filename().generic_string();
            const std::string base = fs::path(root).filename().generic_string();
            const std::string sfx = name.rfind(base, 0) == 0 ? name.substr(base.size()) : "";
            if (sfx.empty() || !find(sfx)) kept.push_back(x);
        }
        extras.swap(kept);
    }
    bool need_den = false;
    for (const auto& x : extras)
        if (const ExtraField* f = extra_field(x); f && f->density) need_den = true;
    if ((run_wrote.size() < wanted.size() || !extras.empty()) && vel && vel->cells > 0 && vel->values > 0 && !(need_den && !den)) {
        const int64_t cube = vel->bytes / vel->values;   // one component's n^3 values
        const MeanFieldWork w = mean_field_work(wanted, run_wrote, extras, {});
        const auto paths = mean_field_paths(root + ".a_vel");
        for (const auto& nm : w.names()) {
            const bool extra = std::find(extras.begin(), extras.end(), nm) != extras.end();
            plan.files.push_back({paths.at(nm), ncomp_of(nm) * cube, vel->sure, extra ? "meanfield-extra" : "meanfield", ""});
        }
        if (w.staged_cubes > 0) {
            const std::string stage = after.stage_dir.empty() ? fs::temp_directory_path().generic_string() : after.stage_dir;
            plan.files.push_back({(fs::path(stage) / "meanfield_stage").generic_string(), w.staged_cubes * cube, vel->sure,
                                  "meanfield-stage", "removed once the mean-field grids are written"});
        }
    }

    // 'lamina tng-fields' (tool_tngfields.cc): a value a cell, in the density's precision
    if (const BinaryFile* like = den ? den : find(".den"); like && !after.tng_fields.empty()) {
        const std::vector<std::string> there = tng_fields_in(fs::path(root).parent_path().generic_string(), {run_cmd[1]});
        for (const std::string& f : after.tng_fields)
            if (std::find(there.begin(), there.end(), f) != there.end())
                plan.files.push_back({root + ".a_" + fieldtable::find(f.c_str(), fieldtable::kAux)->suffix, like->bytes, like->sure, "meanfield-extra", ""});
    }

    // 'lamina coarse' (tool_coarse.cc write_output) on the grids of the run and of the steps above: each grid file of
    // coarse_grid_suffixes that holds whole n^3 cubes, at every level below n that divides it
    if (after.coarse && den && den->cells > 0) {
        const int64_t n = std::llround(std::cbrt(double(den->cells)));
        const int64_t cube = den->bytes;   // the density: one value a cell
        if (n > 0 && n * n * n == den->cells && cube > 0) {
            std::vector<int> levels;
            for (int lv : after.coarse_levels)
                if (lv > 0 && lv < n && n % lv == 0) levels.push_back(lv);
            const auto sfxs = coarse_grid_suffixes();
            const std::string base = fs::path(root).filename().generic_string();
            std::vector<PlannedFile> copies;
            for (const auto& f : plan.files) {
                if (f.step != "run" && !starts_with(f.step, "meanfield")) continue;
                if (!starts_with(f.path, root + ".")) continue;
                const std::string sfx = f.path.substr(root.size() + 1);
                if (std::find(sfxs.begin(), sfxs.end(), sfx) == sfxs.end()) continue;
                if (f.bytes <= 0 || f.bytes % cube != 0) continue;
                for (int lv : levels) {
                    const int64_t k = n / lv;
                    copies.push_back({(fs::path(coarse_dir(root, lv)) / (base + "." + sfx)).generic_string(), f.bytes / (k * k * k),
                                      f.sure, "coarse", f.why});
                }
            }
            plan.files.insert(plan.files.end(), copies.begin(), copies.end());
        }
    }

    // 'lamina bricks' (bricks.cc write_bricks): the grids of n^3 cells that are rows of the field table
    if ((after.bricks || after.bricks_all) && den && den->cells > 0) {
        const int64_t n = std::llround(std::cbrt(double(den->cells))), cells = n * n * n;
        const std::string base = fs::path(root).filename().generic_string();
        const auto first = brick_default_suffixes();
        std::vector<PlannedFile> copies;
        for (const auto& f : plan.files) {
            if ((f.step != "run" && !starts_with(f.step, "meanfield")) || !starts_with(f.path, root + ".")) continue;
            const std::string sfx = f.path.substr(root.size() + 1);
            const bool usual = std::find(first.begin(), first.end(), sfx) != first.end();
            if (!(usual ? after.bricks : after.bricks_all) || f.bytes < cells || f.bytes % cells != 0) continue;
            const std::string bare = starts_with(sfx, "a_") ? sfx.substr(2) : sfx;
            bool row = false;
            for (const auto& r : fieldtable::kRows) row = row || bare == r.suffix;
            if (row)
                copies.push_back({(fs::path(bricks_dir(root)) / (base + "." + sfx)).generic_string(), bricks_bytes(n, f.bytes / cells),
                                  false, usual ? "bricks" : "bricks-extra", "left out when short of disk"});
        }
        plan.files.insert(plan.files.end(), copies.begin(), copies.end());
    }
    // the run's own compact copies or 'lamina explore keep-tessellation', in the folder Explore looks in; a smooth sheet
    // instead: its position and velocity at every site
    if (after.tessellation) {
        const auto given = [&](const char* option) {
            const auto it = std::find(run_cmd.begin(), run_cmd.end(), option);
            return it == run_cmd.end() || it + 1 == run_cmd.end() ? std::string() : *(it + 1);
        };
        int64_t bytes = 0;
        if (given("--ps-elements") == "smooth") {
            const std::string sites = given("--ps-smooth-sites");
            if (const auto particles = snapshot_particles(run_cmd[1]))        // (smooth_sheet.cc sitesPerAxis)
                bytes = 24 * int64_t(std::pow(2. * std::round(0.5 * std::cbrt(double(*particles)) * (sites.empty() ? 2. : std::strtod(sites.c_str(), nullptr))), 3));
        } else if (const auto cost = server_cost(run_cmd[1], ps))
            bytes = int64_t(cost->disk_bytes(true, compact_alone(ps, true, 3)));
        if (bytes > 0)
            plan.files.push_back({(after.tessellation_dir.empty() ? explore::default_cache_dir(fs::path(root).parent_path().generic_string())
                                                                  : after.tessellation_dir) + "/tessellation", bytes, false,
                                  "tessellation", "left out when short of disk"});
    }
    // 'lamina explore tables', of a whole periodic box in 3D
    const auto option = [&](const char* name) { return std::find(run_cmd.begin(), run_cmd.end(), name) != run_cmd.end(); };
    if (const BinaryFile* like = den ? den : find(".den"); like && !after.tables.empty() && option("--periodic") && !option("--grid-window")) {
        const int64_t n = std::llround(std::cbrt(double(like->cells)));
        const std::string kept = cache_root();
        const auto unit = std::find(run_cmd.begin(), run_cmd.end(), "--mpc-unit");
        const double box = h5::file_value(run_cmd[1], "BoxSize").value_or(0) / (run_cmd.end() - unit > 1 ? std::max(1e-9, std::strtod((unit + 1)->c_str(), nullptr)) : 1.);
        const double particles = explore::dark_particles(run_cmd[1]);
        const std::map<std::string, std::pair<std::string, double>> made{
            {"tree", {kept + "/tables/tree", 2 * explore::needs::kRowsBytes + explore::needs::cells_bytes(n)}},
            {"skeleton", {kept + "/skeleton/skeleton", explore::needs::kSkeletonBytes}},
            {"fold_class", {root + ".a_foldClass", ps ? explore::needs::class_bytes(n, 4) : 0}},
            {"nexus_class", {root + ".a_nexusClass", double(like->bytes)}},
            {explore::needs::kFates, {kept + "/tables/fates", explore::needs::kRowsBytes + explore::needs::cells_bytes(n)}}};
        for (const std::string& t : n * n * n == like->cells ? after.tables : std::vector<std::string>{})
            if (const auto& [path, bytes] = made.at(t); bytes > 0) {
                const double memory = explore::needs::memory_bytes(t, n, box, particles, 2);       // (the fates: at least)
                if (memory > physical_memory_bytes()) plan.files.push_back({path, 0, false, t, "needs " + gb::memory(memory) + " of memory", memory});
                else plan.files.push_back({path, int64_t(bytes), false, t, "left out when short of disk"});
            }
    }
    return plan;
}

std::string disk_plan_problem(const DiskPlan& plan) {
    std::string out;
    for (const auto& nd : plan.needs()) {
        if (nd.bytes <= 0) continue;
        const double avail = disk_free_bytes(nd.dir);
        if (avail <= 0 && !fs::exists(nd.dir)) continue;   // no answer: do not guess
        if (avail >= double(nd.bytes)) continue;
        out += "  Error: " + nd.dir + " has " + gb::disk(avail) + " free; this run needs about " + gb::disk(double(nd.bytes)) + "\n";
    }
    return out;
}

// lamina diskplan [--meanfield 0|1|WORDS] [--extra WORDS] [--coarse 0|1] [--stage-dir DIR] [--check] -- <run command>
int run_diskplan(int argc, char** argv) {
    AfterSteps after;
    bool check = false;
    std::vector<std::string> cmd;
    const char* usage =
        "lamina diskplan [options] -- <program> <input> <output root> <options...>\n\n"
        "The files one pipeline step writes, before it runs: the program's own ('--list-outputs'), then what the drivers'\n"
        "after-steps make of them: the mean-field grids and their stage folder (lamina meanfield), the coarse copies\n"
        "(lamina coarse). Tab-separated: one 'DISK-PLAN  <bytes>  <step>  sure|maybe  <path>  <why>' line a file\n"
        "(step: run, meanfield, meanfield-extra, meanfield-stage, coarse, bricks, bricks-extra, tessellation or a table),\n"
        "then one 'DISK-PLAN-NEED  <bytes>  <run>  <meanfield>  <stage>  <coarse>  <folder>' line a file system, the\n"
        "output folder's first (without the bricks, the tessellation and the tables: skipped when the disk is short).\n\n"
        "Options\n"
        "  --meanfield 0|1|WORDS  the default four mean-field grids of a PS-DTFE output, or those named (default 0)\n"
        "  --extra WORDS     the optional mean-field fields (MEAN_FIELD_EXTRA)\n"
        "  --tng-fields WORDS  TNG's own fields (TNG_FIELDS), those whose columns are there\n"
        "  --coarse 0|1      the coarse copies (COARSE_GRIDS for a grid of 512 and up; default 0)\n"
        "  --coarse-levels L the coarse copies' cells a side, space- or comma-separated (default: 512 256, as lamina coarse)\n"
        "  --bricks 0|1|all  the fast-read copies (BRICK_GRIDS for a grid of 512 and up; default 0)\n"
        "  --tessellation 0|1 the tessellation kept for Explore (KEEP_TESSELLATION; default 0)\n"
        "  --tessellation-dir DIR  its folder (TESSELLATION_FOLDER; default: beside the data)\n"
        "  --tables WORDS    the tables of Explore's presets (EXPLORE_TABLES)\n"
        "  --stage-dir DIR   the mean-field step's stage folder (default: the temporary folder)\n"
        "  --check           print 'DISK-PLAN-OK' and exit 0 when every file system has room, else the drivers'\n"
        "                    '  Error: ...' lines and exit 1; exit 3 when the program gives no plan\n";
    int i = 1;
    for (; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        try {
            if (a == "--") {
                ++i;
                break;
            } else if (a == "-h" || a == "--help") {
                std::cout << usage;
                return 0;
            } else if (a == "--meanfield") {
                std::string v = value();
                std::replace(v.begin(), v.end(), ',', ' ');
                std::istringstream w(v);
                std::vector<std::string> names;
                for (std::string n; w >> n;) names.push_back(n);
                after.meanfield = v == "1" ? mean_field_wanted() : mean_field_wanted(names);
            } else if (a == "--extra") {
                after.meanfield_extra = value();
            } else if (a == "--tng-fields") {
                after.tng_fields = tng_fields_of(value());
            } else if (a == "--coarse") {
                after.coarse = value() == "1";
            } else if (a == "--coarse-levels") {
                std::string v = value();
                std::replace(v.begin(), v.end(), ',', ' ');
                std::istringstream w(v);
                after.coarse_levels.clear();
                for (int lv; w >> lv;) after.coarse_levels.push_back(lv);
            } else if (a == "--bricks") {
                const std::string v = value();
                after.bricks_all = v == "all";
                after.bricks = v == "1" || v == "all";
            } else if (a == "--tessellation") {
                after.tessellation = value() == "1";
            } else if (a == "--tessellation-dir") {
                after.tessellation_dir = value();
            } else if (a == "--tables") {
                after.tables = explore::needs::tables_of(value());
            } else if (a == "--stage-dir") {
                after.stage_dir = value();
            } else if (a == "--check") {
                check = true;
            } else {
                std::cerr << "lamina diskplan: unknown option '" << a << "'\n" << usage;
                return 2;
            }
        } catch (const std::exception& e) {
            std::cerr << "lamina diskplan: " << e.what() << "\n";
            return 2;
        }
    }
    for (; i < argc; ++i) cmd.push_back(argv[i]);
    if (cmd.size() < 3) {
        std::cerr << "lamina diskplan: no run command after '--'\n" << usage;
        return 2;
    }
    const DiskPlan plan = disk_plan(cmd, after);
    if (!plan.error.empty()) {
        std::cerr << "lamina diskplan: " << plan.error << "\n";
        return 3;
    }
    if (check) {
        const std::string problem = disk_plan_problem(plan);
        std::cout << (problem.empty() ? "DISK-PLAN-OK\n" : problem);
        return problem.empty() ? 0 : 1;
    }
    for (const auto& f : plan.files)
        std::cout << "DISK-PLAN\t" << f.bytes << "\t" << f.step << "\t" << (f.sure ? "sure" : "maybe") << "\t" << f.path
                  << "\t" << f.why << "\n";
    for (const auto& nd : plan.needs())
        std::cout << "DISK-PLAN-NEED\t" << nd.bytes << "\t" << nd.run << "\t" << nd.meanfield << "\t" << nd.stage << "\t"
                  << nd.coarse << "\t" << nd.dir << "\n";
    return 0;
}

}  // namespace lamina
