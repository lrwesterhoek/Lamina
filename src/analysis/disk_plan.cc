// lamina diskplan and the drivers' disk preflight (disk_plan.h).
#include "disk_plan.h"

#include "../posix_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <sstream>

#include "proc.h"
#include "tools.h"
#include "util.h"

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

// The binary's answer: its files and whether its velocity gradient takes the face route; false (and 'error') when the
// answer holds no complete plan.
bool read_binary_plan(const std::string& text, std::vector<BinaryFile>& files, bool& face, std::string& error) {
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
                error = "the binary's plan line '" + line + "' does not read";
                return false;
            }
            f.sure = how == "sure";
            std::getline(w, f.why);
            if (!f.why.empty() && f.why[0] == ' ') f.why.erase(0, 1);
            sum += f.bytes;
            files.push_back(f);
        } else if (starts_with(line, "OUTPUT-PLAN-ROUTE ")) {
            face = line.find("velocity-gradient face") != std::string::npos;
        } else if (starts_with(line, "OUTPUT-PLAN-TOTAL ")) {
            std::istringstream w(line.substr(18));
            total = bool(w >> total_bytes >> total_files);
        }
    }
    if (!total) {
        error = "the binary listed no outputs ('--list-outputs')";
        return false;
    }
    if (total_bytes != sum || total_files != int64_t(files.size())) {
        error = "the binary's plan does not add up";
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

std::string gb(double bytes) {
    char b[64];
    std::snprintf(b, sizeof b, "%.1f", bytes / 1073741824.0);
    return b;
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
        else if (f.step == "meanfield") nd.meanfield += f.bytes;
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
    bool face = false;
    if (!read_binary_plan(*text, bin, face, plan.error)) return plan;
    const std::string root = run_cmd[2];
    for (const auto& b : bin) plan.files.push_back({root + b.suffix, b.bytes, b.sure, "run", b.why});
    auto find = [&](const std::string& sfx) -> const BinaryFile* {
        for (const auto& b : bin)
            if (b.suffix == sfx) return &b;
        return nullptr;
    };

    // 'lamina meanfield' (tool_meanfield_write.cc write_output) on what the run leaves: the default four of a PS-DTFE
    // output less those a face-gradient run wrote itself, the extras; from the '_a' velocity, in its precision
    std::vector<std::string> extras;
    try {
        extras = extra_fields_of(after.meanfield_extra);
    } catch (const std::exception&) {   // (the drivers refuse an unknown name before any run)
    }
    const bool ps = find(".a_streams") || find(".streams");
    bool defaults = after.meanfield_defaults && ps;
    std::vector<std::string> run_wrote;
    if (defaults && face)
        for (const auto& [nm, _] : mean_field_defaults())
            if (const FieldInfo* fi = field_info(nm); fi && find(".a_" + fi->suffix)) run_wrote.push_back(nm);
    if (run_wrote.size() == mean_field_defaults().size()) defaults = false;   // the run stored the mean field itself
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
    if ((defaults || !extras.empty()) && vel && vel->cells > 0 && vel->values > 0 && !(need_den && !den)) {
        const int64_t cube = vel->bytes / vel->values;   // one component's n^3 values
        // the gradient family comes from the run's own gradient grid when it writes one of the mean flow (standard
        // DTFE, or the face gradient): nothing staged for it (tool_meanfield_write.cc run_gradient_grid)
        const bool run_gradient = find(".a_velGrad") && (face || !ps);
        const MeanFieldWork w = mean_field_work(defaults, run_wrote, extras, {}, run_gradient);
        const auto paths = mean_field_paths(root + ".a_vel");
        for (const auto& nm : w.names()) plan.files.push_back({paths.at(nm), ncomp_of(nm) * cube, vel->sure, "meanfield", ""});
        if (w.staged_cubes > 0) {
            const std::string stage = after.stage_dir.empty() ? fs::temp_directory_path().generic_string() : after.stage_dir;
            plan.files.push_back({(fs::path(stage) / "meanfield_stage").generic_string(), w.staged_cubes * cube, vel->sure,
                                  "meanfield-stage", "removed once the mean-field grids are written"});
        }
    }

    // 'lamina coarse' (tool_coarse.cc write_output) on the run's and the mean-field step's grids: each grid file of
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
                if (f.step != "run" && f.step != "meanfield") continue;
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
    return plan;
}

std::string disk_plan_problem(const DiskPlan& plan) {
    std::string out;
    bool first = true;
    for (const auto& nd : plan.needs()) {
        const bool output_folder = first;
        first = false;
        if (nd.bytes <= 0) continue;
        const double avail = disk_free_bytes(nd.dir);
        if (avail <= 0 && !fs::exists(nd.dir)) continue;   // no answer: do not guess
        if (avail >= double(nd.bytes)) continue;
        // the steps' shares where more than one step writes there
        std::string parts;
        int n_parts = 0;
        auto part = [&](int64_t b, const char* what) {
            if (b <= 0) return;
            parts += (parts.empty() ? "" : ", ") + std::string(what) + " " + gb(double(b));
            ++n_parts;
        };
        part(nd.run, "the run");
        part(nd.meanfield, "the mean-field grids");
        part(nd.stage, "the mean-field step's stage");
        part(nd.coarse, "the coarse copies");
        out += "  Error: '" + nd.dir + "' has " + gb(avail) + " GB free; this run's grids need about " +
               gb(double(nd.bytes)) + " GB" + (output_folder ? "" : " there") + " (" +
               (n_parts > 1 || !output_folder ? parts + "; " : std::string()) + "SPACE_CHECK=0 skips this check)\n";
    }
    return out;
}

// lamina diskplan [--meanfield 0|1] [--extra WORDS] [--coarse 0|1] [--stage-dir DIR] [--check] -- <run command>
int run_diskplan(int argc, char** argv) {
    AfterSteps after;
    bool check = false;
    std::vector<std::string> cmd;
    const char* usage =
        "lamina diskplan [options] -- <binary> <input> <output root> <options...>\n\n"
        "The files one pipeline step writes, before it runs: the binary's own ('--list-outputs'), then what the drivers'\n"
        "after-steps make of them: the mean-field grids and their stage folder (lamina meanfield), the coarse copies\n"
        "(lamina coarse). Tab-separated: one 'DISK-PLAN  <bytes>  <step>  sure|maybe  <path>  <why>' line a file\n"
        "(step: run, meanfield, meanfield-stage, coarse), then one 'DISK-PLAN-NEED  <bytes>  <run>  <meanfield>  <stage>\n"
        "<coarse>  <folder>' line a file system, the output folder's first.\n\n"
        "Options\n"
        "  --meanfield 0|1   the default four mean-field grids of a PS-DTFE output (MEAN_FIELD_GRIDS; default 0)\n"
        "  --extra WORDS     the optional mean-field fields (MEAN_FIELD_EXTRA)\n"
        "  --coarse 0|1      the coarse copies (COARSE_GRIDS for a grid of 512 and up; default 0)\n"
        "  --coarse-levels L the coarse copies' cells a side, space- or comma-separated (default: 512 256, as lamina coarse)\n"
        "  --stage-dir DIR   the mean-field step's stage folder (default: the temporary folder)\n"
        "  --check           print 'DISK-PLAN-OK' and exit 0 when every file system has room, else the drivers'\n"
        "                    '  Error: ...' lines and exit 1; exit 3 when the binary gives no plan\n";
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
                after.meanfield_defaults = value() == "1";
            } else if (a == "--extra") {
                after.meanfield_extra = value();
            } else if (a == "--coarse") {
                after.coarse = value() == "1";
            } else if (a == "--coarse-levels") {
                std::string v = value();
                std::replace(v.begin(), v.end(), ',', ' ');
                std::istringstream w(v);
                after.coarse_levels.clear();
                for (int lv; w >> lv;) after.coarse_levels.push_back(lv);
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
