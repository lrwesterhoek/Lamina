// lamina runs: what earlier runs left on disk, read back from their run logs (runlog.h), as a table or as JSON.
//   lamina runs [scan] [--root DIR] [--dir DIR]... [--json]   every run under a data root and in extra folders
//   lamina runs log LOG [--sim NAME] [--snap N] [--json]       one run log
//   lamina runs diagnose [LOG|-] [--exit-code N]... [--json]   the likely causes of a failure, from a log's tail
//   lamina runs now [--root DIR] [--dir DIR]... [--json]       the runs going on this machine, and its memory
//   lamina runs list, grids, place                             the grids on disk, and new ones (tool_runs_grids.cc)
//   lamina runs parse                                          command lines on stdin as 'now' reads them (tests)
#include <cstdlib>
#include <iostream>
#include <sstream>

#include "../base/cli.h"
#include "../runs/machine.h"
#include "../runs/runlog.h"
#include "tools.h"
#include "../base/util.h"
#include "../../env_knobs.h"
#include "../../gb_units.h"

namespace lamina {

namespace {

namespace rl = runlog;

const char* kUsage =
    "usage: lamina runs [scan] [--root DIR] [--dir DIR]... [--json]\n"
    "       lamina runs log LOG [--sim NAME] [--snap N] [--json]\n"
    "       lamina runs diagnose [LOG|-] [--exit-code N]... [--json]\n"
    "       lamina runs now [--root DIR] [--dir DIR]... [--json]\n"
    "       lamina runs list [--root DIR] [--dir DIR]... [--json]\n"
    "       lamina runs grids RUN [--snapshots N...] [--name PREFIX] [--force] [--dry-run] [PS-DTFE options]\n"
    "       lamina runs place SNAPSHOT [--name PREFIX] [--settings] [--dry-run] [PS-DTFE options]\n\n"
    "What earlier runs left on disk, read back from their run logs.\n\n"
    "  scan      every run under the data folder (<family>/<sim>/snapdir_NNN or <sim>/snapdir_NNN; --root, else\n"
    "            $LAMINA_DATA_ROOT) and in each --dir (folders of own files), one per output name, newest first\n"
    "  log       one run log ('.runlog', '.runlog.failed' or '.runlog.partial')\n"
    "  diagnose  the likely causes of a failed run, from the end of its log (stdin for '-' or none) and its exit codes\n"
    "  now       the DTFE / PS-DTFE runs going on this computer (wherever they were started) with their progress, the\n"
    "            runs that died and left a progress file under the data folder or a --dir, and the free memory\n\n"
    "  list      every output Explore shows, by kind of simulation, box, particles, redshift and grid size:\n"
    "            every simulation under the data folder, wherever in it its grids are, and the runs in each --dir\n"
    "  grids     the density grids of a DMO run's, zoom's or box's snapshots, with the PS-DTFE options its marker file\n"
    "            gives, into RUN/snapdir_NNN, where Explore and the tools look; snapshots that have them are skipped,\n"
    "            grids of an earlier snapshot in its place made again; it stops where the grids there have another size,\n"
    "            window or cells than asked for (--force: made again, --name: a second set).\n"
    "            NNN is TNG's snapshot number at that redshift. Other options go to PS-DTFE (default: --grid 512\n"
    "            --field density_a velocity_a)\n"
    "  place     where 'grids' would write those of one snapshot file, for a script that runs PS-DTFE itself:\n"
    "            prints the output name and makes its folder (--dry-run: not); --settings writes the settings beside them that tell\n"
    "            Explore the box, the redshift and the particles\n\n"
    "--json prints every field of each record (its settings, notes, outputs, the attempt after it) as JSON.";

std::string pad(const std::string& s, size_t w) {
    // pad by characters, not bytes (the options hold '²' and '³')
    size_t chars = 0;
    for (unsigned char c : s) chars += (c & 0xC0) != 0x80;
    return chars >= w ? s : s + std::string(w - chars, ' ');
}

std::string state_word(const rl::RunRecord& r) {
    std::string s = r.ok ? "ok" : (r.attempt_log && r.path == *r.attempt_log) ? r.attempt : "failed";
    if (!r.attempt.empty() && !(r.attempt_log && r.path == *r.attempt_log)) s += ", then " + r.attempt;
    return s;
}

void print_table(const std::vector<rl::RunRecord>& recs) {
    if (recs.empty()) {
        std::cout << "no runs found" << std::endl;
        return;
    }
    std::cout << pad("finished", 17) << "  " << pad("simulation", 16) << pad("snap", 5) << pad("output", 14)
              << pad("program", 18) << pad("time", 13) << pad("memory", 9) << "status / settings\n";
    for (const auto& r : recs) {
        const auto gib = r.footprint_gb ? r.footprint_gb : r.peak_rss_gb;
        const std::string peak = gib ? gb::memory(*gib * gb::kMemory) : "";
        const std::string fin = r.finished ? rl::local_time_text(*r.finished) : "";
        std::cout << pad(fin, 17) << "  " << pad(r.sim.empty() ? "Own file" : r.sim, 16)
                  << pad(r.snap ? std::to_string(*r.snap) : "", 5) << pad(r.prefix, 14) << pad(r.binary, 18)
                  << pad(r.wall_seconds ? rl::format_duration(r.wall_seconds) : "", 13) << pad(peak, 9) << state_word(r);
        const std::string opts = r.options_text();
        if (!opts.empty()) std::cout << "; " << opts;
        std::cout << "\n";
        if (gib && r.planned_gb && *gib > 1.15 * *r.planned_gb)
            std::cout << "    warning: more memory than planned (" << gb::memory(*r.planned_gb * gb::kMemory) << ")\n";
        for (const auto& [lvl, msg] : rl::stale_reasons(r)) std::cout << "    " << lvl << ": " << msg << "\n";
    }
    std::cout.flush();
}

int cmd_scan(int argc, char** argv) {
    po::options_description opts("lamina runs scan");
    opts.add_options()("help,h", "")("root", po::value<std::string>(), "")(
        "dir", po::value<std::vector<std::string>>()->composing(), "")("json", po::bool_switch(), "");
    po::variables_map vm;
    if (!cli_parse("runs", argc, argv, opts, {}, vm)) return 2;
    if (vm.count("help")) {
        std::cout << kUsage << std::endl;
        return 0;
    }
    std::string root;
    if (vm.count("root")) root = vm["root"].as<std::string>();
    else if (const char* e = ::Env::value("LAMINA_DATA_ROOT")) root = e;
    const auto dirs = vm.count("dir") ? vm["dir"].as<std::vector<std::string>>() : std::vector<std::string>{};
    const auto recs = rl::scan_runs(root, dirs);
    if (vm["json"].as<bool>()) {
        json::array a;
        for (const auto& r : recs) a.emplace_back(r.to_json());
        std::cout << py_json_dumps(a, 1) << std::endl;
    } else {
        print_table(recs);
    }
    return 0;
}

int cmd_log(int argc, char** argv) {
    po::options_description opts("lamina runs log");
    opts.add_options()("help,h", "")("log", po::value<std::string>(), "")("sim", po::value<std::string>()->default_value(""), "")(
        "snap", po::value<long long>(), "")("json", po::bool_switch(), "");
    po::positional_options_description pos;
    pos.add("log", 1);
    po::variables_map vm;
    if (!cli_parse("runs", argc, argv, opts, pos, vm)) return 2;
    if (vm.count("help") || !vm.count("log")) {
        (vm.count("help") ? std::cout : std::cerr) << kUsage << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    std::optional<int64_t> snap;
    if (vm.count("snap")) snap = vm["snap"].as<long long>();
    const auto rec = rl::parse_runlog(vm["log"].as<std::string>(), vm["sim"].as<std::string>(), snap);
    if (vm["json"].as<bool>()) std::cout << py_json_dumps(rec.to_json(), 1) << std::endl;
    else print_table({rec});
    return 0;
}

int cmd_diagnose(int argc, char** argv) {
    po::options_description opts("lamina runs diagnose");
    opts.add_options()("help,h", "")("log", po::value<std::string>()->default_value("-"), "")(
        "exit-code", po::value<std::vector<long long>>()->composing(), "")("json", po::bool_switch(), "");
    po::positional_options_description pos;
    pos.add("log", 1);
    po::variables_map vm;
    if (!cli_parse("runs", argc, argv, opts, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << kUsage << std::endl;
        return 0;
    }
    const std::string src = vm["log"].as<std::string>();
    std::string bytes;
    if (src == "-") {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        bytes = ss.str();
    } else {
        bytes = read_text(src);
    }
    std::vector<int64_t> codes;
    if (vm.count("exit-code"))
        for (auto c : vm["exit-code"].as<std::vector<long long>>()) codes.push_back(c);
    const auto found = rl::diagnose(rl::utf8_replace(bytes), codes);
    if (vm["json"].as<bool>()) {
        json::array a;
        for (const auto& d : found) a.emplace_back(json::object{{"title", d.title}, {"advice", d.advice}, {"action", d.action}});
        std::cout << py_json_dumps(a, 1) << std::endl;
    } else if (found.empty()) {
        std::cout << "no likely cause found" << std::endl;
    } else {
        for (const auto& d : found) std::cout << d.title << ": " << d.advice << "\n";
        std::cout.flush();
    }
    return 0;
}

namespace mc = machine;

std::pair<std::string, std::vector<std::string>> root_and_dirs(const po::variables_map& vm) {
    std::string root;
    if (vm.count("root")) root = vm["root"].as<std::string>();
    else if (const char* e = ::Env::value("LAMINA_DATA_ROOT")) root = e;
    return {root, vm.count("dir") ? vm["dir"].as<std::vector<std::string>>() : std::vector<std::string>{}};
}

int cmd_now(int argc, char** argv) {
    po::options_description opts("lamina runs now");
    opts.add_options()("help,h", "")("root", po::value<std::string>(), "")(
        "dir", po::value<std::vector<std::string>>()->composing(), "")("json", po::bool_switch(), "");
    po::variables_map vm;
    if (!cli_parse("runs", argc, argv, opts, {}, vm)) return 2;
    if (vm.count("help")) {
        std::cout << kUsage << std::endl;
        return 0;
    }
    const auto [root, dirs] = root_and_dirs(vm);
    const mc::Memory mem = mc::memory_status();
    const mc::Processes procs = mc::dtfe_processes(0.0);
    const auto entries = mc::running_now(mc::progress_files(root, dirs), procs);
    if (vm["json"].as<bool>()) {
        json::array a;
        for (const auto& e : entries) a.emplace_back(e.to_json());
        json::object o{{"memory", mem.to_json()}, {"processes", mc::processes_json(procs)}, {"running", a},
                       {"memory_text", mc::memory_text(mem, &procs)}};
        std::cout << py_json_dumps(o, 1) << std::endl;
        return 0;
    }
    std::cout << mc::memory_text(mem, &procs) << "\n";
    if (!entries.empty()) {
        std::vector<std::vector<std::string>> rows{{}};
        for (const char* c : mc::kRunningColumns) rows[0].push_back(c);
        for (const auto& e : entries) rows.push_back(mc::running_cells(e));
        std::vector<size_t> w(rows[0].size(), 0);
        auto chars = [](const std::string& s) {
            size_t n = 0;
            for (unsigned char c : s) n += (c & 0xC0) != 0x80;
            return n;
        };
        for (const auto& r : rows)
            for (size_t c = 0; c + 1 < r.size(); c++) w[c] = std::max(w[c], chars(r[c]));
        for (const auto& r : rows) {
            for (size_t c = 0; c < r.size(); c++) std::cout << (c + 1 < r.size() ? pad(r[c], w[c] + 2) : r[c]);
            std::cout << "\n";
        }
    }
    std::cout << mc::running_note(entries) << std::endl;
    return 0;
}

// each stdin line as the Running-now panel reads a command line: {exe, input, output, sim, snap}, ps's elapsed time
// of the line, and its kind as a child of this process (ppid = me) and of another
int cmd_parse() {
    json::array out;
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto d = mc::parse_run_args(line);
        const auto et = mc::etime_seconds(line);
        out.emplace_back(json::object{{"exe", d.exe}, {"input", d.input}, {"output", d.output}, {"sim", d.sim},
                                      {"snap", d.snap ? json::value(*d.snap) : json::value(nullptr)},
                                      {"etime", et ? json::value(*et) : json::value(nullptr)},
                                      {"own_kind", mc::process_kind(7, line, 7)},
                                      {"other_kind", mc::process_kind(7, line, 8)}});
    }
    std::cout << py_json_dumps(out, 1) << std::endl;
    return 0;
}

}  // namespace

int run_runs(int argc, char** argv) {
    // argv[0] is 'runs'; a first word that names a mode picks it, else the scan
    if (argc >= 2) {
        const std::string mode = argv[1];
        if (mode == "scan") return cmd_scan(argc - 1, argv + 1);
        if (mode == "log") return cmd_log(argc - 1, argv + 1);
        if (mode == "diagnose") return cmd_diagnose(argc - 1, argv + 1);
        if (mode == "now") return cmd_now(argc - 1, argv + 1);
        if (mode == "list") return run_runs_list(argc - 1, argv + 1);
        if (mode == "grids") return run_runs_grids(argc - 1, argv + 1);
        if (mode == "place") return run_runs_place(argc - 1, argv + 1);
        if (mode == "parse") return cmd_parse();
    }
    return cmd_scan(argc, argv);
}

}  // namespace lamina
