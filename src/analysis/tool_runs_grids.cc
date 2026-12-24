// lamina runs list | grids | place: the grids on disk by simulation, and new ones where every tool finds them
// (run_layout.h: <run>/snapdir_NNN/<prefix>.*, their settings beside them).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>

#include "cli.h"
#include "explore_data.h"
#include "proc.h"
#include "run_layout.h"
#include "runlog.h"
#include "tools.h"
#include "util.h"
#include "../env_knobs.h"
#include "../gb_units.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
namespace ex = explore;

std::string fmt_s(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}
size_t chars(const std::string& s) {
    return size_t(std::count_if(s.begin(), s.end(), [](unsigned char c) { return (c & 0xC0) != 0x80; }));
}
std::string file_name(const std::string& p) { return p.substr(p.find_last_of('/') + 1); }

// the words of a command line this tool reads itself; the others are PS-DTFE's
struct Args {
    std::string target, name = "ps_output";
    std::vector<int> snapshots;
    bool force = false, dry = false, settings = false, help = false;
    std::vector<std::string> rest;
};
Args read_args(int argc, char** argv) {
    Args a;
    po::options_description own;
    own.add_options()
        ("help,h", po::bool_switch(&a.help), "")
        ("name", po::value<std::string>(&a.name), "")
        ("snapshots", po::value<std::vector<int>>(&a.snapshots)->multitoken(), "")
        ("force", po::bool_switch(&a.force), "")
        ("dry-run", po::bool_switch(&a.dry), "")
        ("settings", po::bool_switch(&a.settings), "");
    std::vector<std::string> mine;
    for (int i = 1; i < argc; i++) {
        const std::string w = argv[i];
        const auto* o = w == "-h" ? own.find_nothrow("help", false)
                        : w.rfind("--", 0) == 0 && w.size() > 2 ? own.find_nothrow(w.substr(2), false) : nullptr;
        if (o) {
            mine.push_back(w == "-h" ? "--help" : w);
            const bool many = o->semantic()->max_tokens() > 1;
            for (unsigned n = 0; n < o->semantic()->max_tokens() && i + 1 < argc; n++) {
                if (many && !std::isdigit((unsigned char)argv[i + 1][0])) break;
                mine.push_back(argv[++i]);
            }
        } else if (a.target.empty() && w[0] != '-') a.target = w;
        else if (w != "--") a.rest.push_back(w);
    }
    po::variables_map vm;
    po::store(po::command_line_parser(mine).options(own).run(), vm);
    po::notify(vm);
    if (a.name.empty() || a.name.find('/') != std::string::npos) throw std::runtime_error("--name takes a file name, such as ps_output512");
    return a;
}

// The run's PS-DTFE options with lengths in Mpc (its marker file has them for Mpc/h) and this command line's instead of
// its own where both give one.
std::vector<std::string> options_of(const runs::Run& r, const std::vector<std::string>& given) {
    auto is_option = [](const std::string& w) { return w.size() > 1 && w[0] == '-' && !std::isdigit((unsigned char)w[1]) && w[1] != '.'; };
    const std::set<std::string> grid = {"-g", "--grid"}, field = {"-f", "--field"};
    std::set<std::string> have;
    for (const auto& w : given)
        if (is_option(w)) have.insert(grid.count(w) || w.rfind("-g", 0) == 0 ? "--grid" : field.count(w) ? "--field" : w == "-p" ? "--periodic" : w);
    std::vector<std::string> own, out;
    {
        std::istringstream in(r.flags);
        for (std::string w; in >> w;) own.push_back(w);
    }
    if (std::find(own.begin(), own.end(), "--periodic") == own.end()) own.insert(own.begin(), "--periodic");
    const std::string ics = r.folder + "/ics/ics.hdf5";
    for (size_t i = 0; i < own.size();) {
        size_t j = i + 1;
        while (j < own.size() && !is_option(own[j])) j++;
        const std::string opt = own[i];
        std::error_code ec;
        const bool drop = have.count(opt) || (opt == "--ps-lagrangian-input" && !fs::is_regular_file(ics, ec));
        if (!drop) {
            out.push_back(opt);
            for (size_t k = i + 1; k < j; k++) {
                if (opt == "--mpc-unit" && r.h > 0) out.push_back(fmt_s("%.10g", r.h));
                else if (opt == "--grid-window" && r.h > 0) out.push_back(fmt_s("%.10g", std::stod(own[k]) / r.h));
                else if (opt == "--ps-lagrangian-input") out.push_back(ics);
                else out.push_back(own[k]);
            }
        }
        i = j;
    }
    if (!have.count("--grid") && std::find(out.begin(), out.end(), "--grid") == out.end()) out.insert(out.end(), {"--grid", "512"});
    if (!have.count("--field")) out.insert(out.end(), {"--field", "density_a", "velocity_a"});
    out.insert(out.end(), given.begin(), given.end());
    // the run's window as a cube of whole cells of the grid it is of: Explore shows cubes
    if (const auto w = std::find(out.begin(), out.end(), "--grid-window"); !have.count("--grid-window") && out.end() - w > 6) {
        int64_t cells = 0;
        for (size_t i = 0; i + 1 < out.size(); i++)
            if (grid.count(out[i])) cells = std::atoll(out[i + 1].c_str());
        std::vector<double> v;
        for (int k = 1; k <= 6; k++) v.push_back(std::stod(*(w + k)));
        const auto cube = runs::cube_window(v, r.box, cells);
        for (int k = 1; k <= 6; k++) *(w + k) = fmt_s("%.10g", cube[size_t(k - 1)]);
    }
    return out;
}

std::string joined(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& w : v) s += (s.empty() ? "" : " ") + w;
    return s;
}

void write_settings(const runs::Run& r, int own, const std::string& root, const std::vector<std::string>& options) {
    // (the options as given to PS-DTFE: a window already in Mpc)
    json::object s = runs::grid_settings(r, own, options);
    if (json::value* w = s.if_contains("window"); w && r.h > 0)
        for (auto& v : w->as_array()) v = v.to_number<double>() * r.h;
    write_text_atomic(root + ".gui.json", py_json_dumps(s, 1) + "\n");
}

bool grids_there(const std::string& root) {
    std::error_code ec;
    return fs::is_regular_file(root + ".a_den", ec) || fs::is_regular_file(root + ".den", ec);
}

int complain(const char* mode, const std::string& what) {
    std::cerr << "lamina runs " << mode << ": " << what << std::endl;
    return 2;
}

}  // namespace

int run_runs_list(int argc, char** argv) {
    po::options_description opts("lamina runs list");
    opts.add_options()("root", po::value<std::string>(), "")("dir", po::value<std::vector<std::string>>()->composing(), "")(
        "json", po::bool_switch(), "");
    po::variables_map vm;
    if (!cli_parse("runs list", argc, argv, opts, {}, vm)) return 2;
    std::string root;
    if (vm.count("root")) root = vm["root"].as<std::string>();
    else if (const char* e = ::Env::value("LAMINA_DATA_ROOT")) root = e;
    std::vector<std::shared_ptr<const ex::OutputSet>> outs;
    for (const auto& [t, o] : ex::find_outputs(root, vm.count("dir") ? vm["dir"].as<std::vector<std::string>>() : std::vector<std::string>{}))
        outs.push_back(o);
    std::stable_sort(outs.begin(), outs.end(), [](const auto& a, const auto& b) { return ex::output_less(*a, *b); });
    if (vm["json"].as<bool>()) {
        json::array a;
        for (const auto& o : outs) {
            const auto snap = o->snapshot_file();
            auto opt = [](const auto& v) { return v ? json::value(*v) : json::value(nullptr); };
            const double box = o->run && o->run->box > 0 ? o->run->box : 0;
            a.push_back(json::object{{"kind", runs::kind_key(ex::output_kind(*o))},
                                     {"simulation", ex::output_group(*o)},
                                     {"run", o->run ? json::value(o->run->folder) : json::value(nullptr)},
                                     {"box_mpc", box > 0 ? json::value(box) : json::value(nullptr)},
                                     {"particles", o->run && o->run->particles > 0 ? json::value(o->run->particles) : json::value(nullptr)},
                                     {"variant", o->run ? o->run->variant : ""},
                                     {"snapshot", opt(o->snap)},
                                     {"redshift", opt(o->redshift)},
                                     {"grid", o->n},
                                     {"grid_box_mpc", o->box ? json::value(o->length()[0]) : json::value(nullptr)},
                                     {"dim", o->dim},
                                     {"method", ex::method_label(*o)},
                                     {"root", o->root},
                                     {"snapshot_file", opt(snap)},
                                     {"bytes", ex::output_bytes(*o)}});
        }
        std::cout << py_json_dumps(a, 1) << std::endl;
        return 0;
    }
    if (outs.empty()) {
        std::cout << "no grids found" << std::endl;
        return 0;
    }
    std::vector<std::vector<std::string>> rows{{"", "snapshot", "redshift", "grid", "method", "output", "size"}};
    std::vector<std::string> heads{""};
    std::string last_kind, last_sim;
    for (const auto& o : outs) {
        const std::string kind = runs::kind_title(ex::output_kind(*o)), sim = ex::output_group(*o);
        std::string head;
        if (kind != last_kind) head = kind + "\n";
        if (kind != last_kind || sim != last_sim) {
            const std::string size = o->run ? o->run->size_text() : "", var = o->run ? o->run->variant : "";
            if (sim != kind) head += "  " + sim + (size.empty() ? "" : "  (" + size + (var.empty() ? "" : ", " + var) + ")") + "\n";
        }
        last_kind = kind, last_sim = sim;
        heads.push_back(head);
        const std::string dir = o->dir;
        rows.push_back({"   ", o->snap ? fmt_s("%03.0f", double(*o->snap)) : "", o->redshift ? "z = " + fmt_s("%.2f", *o->redshift) : "",
                        std::to_string(o->n) + (o->dim == 2 ? "²" : "³"), ex::method_label(*o),
                        (o->run && o->root.rfind(o->run->folder + "/", 0) == 0 ? o->root.substr(o->run->folder.size() + 1) : o->root),
                        gb::disk(double(ex::output_bytes(*o)))});
    }
    std::vector<size_t> w(rows[0].size(), 0);
    for (const auto& r : rows)
        for (size_t c = 0; c < r.size(); c++) w[c] = std::max(w[c], chars(r[c]));
    for (size_t i = 0; i < rows.size(); i++) {
        std::cout << heads[i];
        for (size_t c = 0; c < rows[i].size(); c++)
            std::cout << rows[i][c] << (c + 1 < rows[i].size() ? std::string(w[c] - chars(rows[i][c]) + 2, ' ') : "");
        std::cout << "\n";
    }
    std::cout.flush();
    return 0;
}

int run_runs_place(int argc, char** argv) {
    try {
        const Args a = read_args(argc, argv);
        if (a.help || a.target.empty()) {
            (a.help ? std::cout : std::cerr) << "usage: lamina runs place SNAPSHOT [--name PREFIX] [--settings] [--dry-run] [PS-DTFE options]" << std::endl;
            return a.help ? 0 : 2;
        }
        const std::string dir = runs::grids_folder_of(a.target);
        const std::string folder = runs::marked_folder(a.target);
        if (dir.empty() || folder.empty())
            return complain("place", a.target + " is not a snapshot of a run 'lamina twin', 'lamina zoom' or 'lamina box-set' made "
                                                "(<run>/output/snapshot_NNN.hdf5 beside its twin.json or zoom.json)");
        const auto run = runs::read_run(folder);
        const std::string root = dir + "/" + a.name, name = file_name(lamina_slashes(a.target));
        if (!a.dry) fs::create_directories(dir);
        if (a.settings && !a.dry) {
            const int own = std::stoi(name.substr(9));
            write_settings(*run, own, root, options_of(*run, a.rest));
        }
        std::cout << root << std::endl;
        return 0;
    } catch (const std::exception& e) {
        return complain("place", e.what());
    }
}

int run_runs_grids(int argc, char** argv) {
    try {
        const Args a = read_args(argc, argv);
        if (a.help || a.target.empty()) {
            (a.help ? std::cout : std::cerr)
                << "usage: lamina runs grids RUN [--snapshots N...] [--name PREFIX] [--force] [--dry-run] [PS-DTFE options]" << std::endl;
            return a.help ? 0 : 2;
        }
        const std::string folder = runs::marked_folder(a.target, a.target);
        const auto run = folder.empty() ? nullptr : runs::read_run(folder);
        if (!run || run->flags.empty())
            return complain("grids", a.target + " has no twin.json or zoom.json with PS-DTFE options: use 'lamina run ps' for a TNG or Quijote simulation");
        std::vector<int> todo = runs::snapshots_there(*run);
        if (todo.empty()) return complain("grids", "no snapshots in " + folder + "/output");
        for (const int n : a.snapshots)
            if (std::find(todo.begin(), todo.end(), n) == todo.end())
                return complain("grids", "no snapshot " + std::to_string(n) + " in " + folder + "/output");
        if (!a.snapshots.empty()) todo = a.snapshots;
        std::string ps = (fs::path(self_exe_path()).parent_path() / "PS-DTFE").generic_string();
        if (const std::string found = which(ps); !found.empty()) ps = found;     // (Windows: PS-DTFE.exe)
        else if (!a.dry) return complain("grids", "no PS-DTFE program at " + ps + " (make PS-DTFE)");
        const std::vector<std::string> options = options_of(*run, a.rest);
        int failed = 0;
        for (const int own : todo) {
            const std::string root = runs::snapdir(*run, own) + "/" + a.name, file = runs::snapshot_file(*run, own);
            const std::string what = file_name(file);
            if (grids_there(root) && !a.force) {
                std::cout << what << ": grids there, skipped (" << root << ")" << std::endl;
                continue;
            }
            std::vector<std::string> cmd = {ps, file, root};
            cmd.insert(cmd.end(), options.begin(), options.end());
            std::cout << what << " -> " << root << "\n" << joined(cmd) << std::endl;
            if (a.dry) continue;
            fs::create_directories(fs::path(root).parent_path());
            const std::string log = root + ".runlog.partial";
            int rc = 1;
            {
                std::ofstream lf(log, std::ios::binary | std::ios::trunc);
                ChildSpec spec;
                spec.argv = cmd;
                spec.pipe_stdout = true;
                spec.stderr_to_stdout = true;
                Child c(spec);
                std::string line;
                while (c.read_line(line)) {
                    lf << line << std::endl;
                    std::cout << line << std::endl;
                }
                rc = c.wait();
            }
            runlog::finish_runlog(log, rc);
            if (rc == 0) write_settings(*run, own, root, options);
            else failed++;
        }
        if (failed) std::cerr << "lamina runs grids: " << failed << " snapshot(s) failed, see their .runlog.failed" << std::endl;
        return failed ? 1 : 0;
    } catch (const std::exception& e) {
        return complain("grids", e.what());
    }
}

}  // namespace lamina
