// lamina explore tables: what Explore's presets read besides an output's grids, made ahead and where they look for it
// (preset_needs.h): the void trees and fates, the caustic skeleton, and the fold and NEXUS+ classes beside the grids. The
// runs call it after each snapshot (EXPLORE_TABLES), the app for "Make missing files" and a preset that is grey.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "../../gb_units.h"
#include "../../posix_compat.h"

#include "../explore/caustic_skeleton.h"
#include "../explore/explore_zoom.h"
#include "../base/h5util.h"
#include "../jobs/preset_needs.h"
#include "../base/proc.h"
#include "../runs/run_times.h"
#include "../runs/runlog.h"
#include "tools.h"
#include "../base/util.h"
#include "../voids/void_tables.h"

extern char** environ;

namespace lamina {

namespace fs = std::filesystem;
namespace ex = explore;
namespace needs = explore::needs;

namespace {
const char* kTablesUsage =
    "usage: lamina explore tables OUTPUT_ROOT... [--make WORDS] [--root DIR] [--ics FILE] [--strict] [--plan]\n\n"
    "Makes what Explore's presets read besides the grids, each only where it is not up to date:\n"
    "tree, skeleton, fold_class, nexus_class and fates (default: all).\n\n"
    "  --make WORDS  those of them, with spaces or commas\n"
    "  --root DIR    the data folder: the other snapshots of the run, for the fates\n"
    "  --ics FILE    the initial conditions (default: the output's own)\n"
    "  --strict      one left out for want of memory or disk is a failure\n"
    "  --plan        only say where each lies and what is still to make\n";

// a program of lamina's, its own lines kept for a failure: the last one it wrote is why. '' when it ended well
std::string run_quietly(std::vector<std::string> args, const ex::OutputSet& o) {
    std::vector<std::string> env;
    for (char** e = environ; *e; e++) {
        const std::string v = *e;
        if (v.rfind("LAMINA_SMOOTH_MPC=", 0) != 0 && v.rfind("CLICOLOR_FORCE=", 0) != 0 && v.rfind("LAMINA_DATA_ROOT=", 0) != 0 &&
            !(v.rfind("LAMINA_SIM=", 0) == 0 && !o.sim.empty()))
            env.push_back(v);
    }
    if (!o.sim.empty()) env.push_back("LAMINA_SIM=" + o.sim);       // (as the app's helper: explore_tables.cc)
    env.push_back("LAMINA_DATA_ROOT=" + fs::path(o.dir).parent_path().parent_path().generic_string());
    ChildSpec spec;
    spec.argv = std::move(args);
    spec.argv.insert(spec.argv.begin(), self_exe_path());
    spec.env = &env;
    spec.pipe_stdout = true, spec.stderr_to_stdout = true;
    Child child(spec);
    std::string line, last;
    while (child.read_line(line))
        if (const std::string said = runlog::py_strip(line); !said.empty()) last = said;
    const int rc = child.wait();
    if (rc == 0) return "";
    if (rc == -9 || rc == 137) return ex::kKilled;
    const size_t at = last.find("error: ");
    return last.empty() ? "it ended with exit code " + std::to_string(rc) : at == std::string::npos ? last : last.substr(at + 7);
}

// one table's files that are not there yet; throws where it goes wrong
void make(const std::string& table, const needs::Output& o, const std::vector<needs::Output>& all, const needs::Places& at,
          const std::vector<std::string>& todo) {
    auto child = [&](const std::vector<std::string>& args) {
        if (const std::string why = run_quietly(args, *o); !why.empty()) throw std::runtime_error(why);
    };
    const std::string density = o->file("density")->path;
    const double side = o->length()[0];
    if (table == "skeleton") {
        std::string why;
        const auto in = ex::skel::inputs(*o, at.ics, at.roots, &why);
        if (!in) throw std::runtime_error(why);
        const double smoothing = ex::skel::default_smoothing(*in);
        (void)ex::skel::skeleton(*in, smoothing);
        ex::skel::drop();
        if (!file_stamp(ex::skel::kept_file(*in, smoothing)).ok()) throw std::runtime_error("no room for it in " + cache_root() + "/skeleton");
    } else if (table == "fold_class") {
        const needs::Start start = needs::start_of(*o, at);
        std::vector<std::string> args{"fold-class", o->root, "--snapshot", start.snapshot};
        if (!start.ics.empty()) args.insert(args.end(), {"--ics", start.ics});
        child(args);
    } else if (table == "nexus_class") {
        child({"nexus", o->root, "--halos", "none"});
    } else {
        for (const std::string& file : todo) {
            std::error_code ec;
            fs::create_directories(fs::path(file).parent_path(), ec);
            if (table == needs::kFates) {
                std::vector<std::string> densities;
                for (const auto& x : needs::run_of(o, all)) densities.push_back(x->file("density")->path);
                child(ex::tables::fates_args(densities, ex::tables::fates_smoothing(side), ex::tables::kCells, file));
            } else {
                const double sigma = ex::tables::tree_smoothing(side);
                const bool whole = file == ex::tables::tree_file(density, sigma, 0);
                child(ex::tables::tree_args(density, whole ? sigma : ex::tables::inside_smoothing(side), whole ? 0 : ex::tables::kCells, file));
            }
            if (!ex::tables::kept(file)) throw std::runtime_error("nothing written to " + file);
            ex::tables::prune(file);
        }
    }
}
}  // namespace

int explore_tables_tool(int argc, char** argv) {
    std::vector<std::string> roots, words;
    std::string data_root, make_text = "all";
    needs::Places at;
    bool plan = false, strict = false;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--root" && i + 1 < argc) data_root = argv[++i];
        else if (a == "--make" && i + 1 < argc) make_text = argv[++i];
        else if (a == "--ics" && i + 1 < argc) at.ics = argv[++i];
        else if (a == "--strict") strict = true;
        else if (a == "--plan") plan = true;
        else if (a == "-h" || a == "--help") return std::cout << kTablesUsage, 0;
        else if (a.rfind("--", 0) == 0) return std::cerr << kTablesUsage, 2;
        else roots.push_back(a);
    }
    try {
        words = needs::tables_of(make_text);
    } catch (const std::exception& e) {
        std::cerr << "lamina explore tables: " << e.what() << std::endl;
        return 2;
    }
    if (roots.empty()) return std::cerr << kTablesUsage, 2;
    at.roots = ex::ic_search_roots(data_root);

    // the outputs as the app lists them: the tables' names hold their files, and a run's fates all of its snapshots, also
    // those of a run outside the data folder
    std::vector<std::string> dirs, look_in;
    for (const std::string& r : roots) {
        const fs::path dir(canonical_path(fs::absolute(r).parent_path().generic_string()));
        dirs.push_back(dir.generic_string());
        const std::string run = (dir.filename().generic_string().rfind("snapdir_", 0) == 0 ? dir.parent_path() : dir).generic_string();
        if (std::find(look_in.begin(), look_in.end(), run) == look_in.end()) look_in.push_back(run);
    }
    std::vector<needs::Output> all;
    for (const auto& [title, o] : ex::find_outputs(data_root, look_in)) all.push_back(o);
    auto found = [&](size_t i) -> needs::Output {
        const std::string want = (fs::path(dirs[i]) / fs::path(roots[i]).filename()).generic_string();
        for (const auto& o : all)
            if (canonical_path(o->dir) + "/" + o->prefix == want) return o;
        const auto o = ex::opened_output(want);
        return o && *o ? o : nullptr;
    };
    int failed = 0;
    // (the fates once every snapshot has the rest)
    std::vector<std::string> each = words;
    std::erase(each, needs::kFates);
    const bool fates = each.size() < words.size();
    for (int round = 0; round < 2; round++) {
        for (size_t i = 0; i < roots.size() && (round == 0 ? !each.empty() : fates); i++) {
            const needs::Output o = found(i);
            const std::string which = roots.size() > 1 ? " of " + fs::path(dirs[i]).filename().generic_string() : "";
            if (!o) {
                std::cout << "  No tables for Explore: no grids found at " << roots[i] << std::endl;
                if (round == 0 || each.empty()) failed++;
                continue;
            }
            for (const std::string& t : round == 0 ? each : std::vector<std::string>{needs::kFates}) {
                const std::string name = needs::label_of(t) + which;
                const needs::State s = needs::state_of(t, o, all, at);
                if (plan) {
                    const char* state = !s.why.empty() ? "none" : s.todo.empty() ? "ready" : "todo";
                    std::cout << "TABLE\t" << t << "\t" << state << "\t" << int64_t(s.bytes) << "\t" << s.why;
                    for (const std::string& f : s.files) std::cout << "\t" << f;
                    std::cout << std::endl;
                    continue;
                }
                if (!s.why.empty()) {
                    std::cout << "  " << name << ": not made, " << s.why << std::endl;
                    continue;
                }
                if (s.todo.empty()) {
                    std::cout << "  " << name << ": up to date" << std::endl;
                    continue;
                }
                const auto left_out = [&](const std::string& why) {
                    std::cout << "  " << (strict ? "WARNING: " + name + " not made: " : name + ": not made, ") << why << std::endl;
                    failed += strict;
                };
                const std::string on = nearest_folder(fs::path(s.todo[0]).parent_path().generic_string());
                if (const double free = disk_free_bytes(on), keep = needs::keep_free(s.bytes); free - s.bytes < keep) {
                    left_out("about " + gb::disk(s.bytes) + " in " + on + " would leave less than " + gb::disk(keep) + " free (" + gb::disk(free) + " free)");
                    continue;
                }
                // (the skeleton looks for itself)
                const double memory = t == "skeleton" ? 0 : needs::memory_bytes(t, o->n, o->length()[0], ex::dark_particles(o->snapshot_file().value_or("")),
                                                                                t == needs::kFates ? needs::run_of(o, all).size() : 1);
                if (const double free = available_memory_bytes(); free > 0 && memory > free) {
                    left_out("needs " + gb::memory(memory) + " of memory, " + gb::memory(free) + " free");
                    continue;
                }
                const auto t0 = std::chrono::steady_clock::now();
                try {
                    make(t, o, all, at, s.todo);
                    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "  " << name << ": " << times::duration(took) << std::endl;
                    if (fates && round) {                        // (jobs_custom.cc snapshots_time; the rest: the drivers' "after grids")
                        times::Timing w;
                        w.kind = "void fates", w.what = o->sim, w.engine = "CPU", w.seconds = took, w.peak_gb = times::own_peak_gb(true);
                        w.cells = std::pow(double(o->n), 3) * double(needs::run_of(o, all).size());
                        times::record(w);
                    }
                } catch (const std::exception& e) {
                    std::cout << "  WARNING: " << name << " not made: " << e.what() << std::endl;
                    failed++;
                }
            }
        }
    }
    return failed ? 1 : 0;
}

}  // namespace lamina
