// 'lamina manifest' and the run record of an output's manifest (manifest.h): what a run wrote, checked against the
// binary's own plan of its files (--list-outputs, disk_plan.h), and whether that record still holds for a command.
#include <algorithm>
#include <filesystem>
#include <functional>
#include <iostream>

#include "../grids/bricks.h"
#include "../jobs/disk_plan.h"
#include "../grids/fieldset.h"
#include "../runs/manifest.h"
#include "../runs/runlog.h"
#include "tools.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

json::object stamp_object(const FileStamp& st) {
    json::object o;
    o["size"] = st.size;
    o["mtime_ns"] = st.mtime_ns;
    return o;
}

bool stamp_holds(const std::string& path, const json::value& rec) {
    if (!rec.is_object()) return false;
    const FileStamp st = file_stamp(path);
    const auto& o = rec.as_object();
    return st.ok() && o.contains("size") && o.contains("mtime_ns") && json_int(o.at("size")) == st.size &&
           json_int(o.at("mtime_ns")) == st.mtime_ns;
}

// the arguments a run record compares: the command after the binary, without '--resume' (which only says how a killed
// run is to go on, not what it writes)
json::array record_arguments(const std::vector<std::string>& cmd) {
    json::array a;
    for (size_t i = 1; i < cmd.size(); ++i)
        if (cmd[i] != "--resume") a.emplace_back(cmd[i]);
    return a;
}

// the files a run reads, as its arguments name them: every argument after the binary that is an existing regular
// file (the snapshot, the initial positions, a points file), the output root aside
json::object input_stamps(const std::vector<std::string>& cmd) {
    json::object in;
    for (size_t i = 1; i < cmd.size(); ++i) {
        std::error_code ec;
        if (i == 2 || cmd[i].rfind("--", 0) == 0 || !fs::is_regular_file(cmd[i], ec)) continue;
        in[cmd[i]] = stamp_object(file_stamp(cmd[i]));
    }
    return in;
}

}  // namespace

RunRecord record_run(const std::vector<std::string>& cmd, std::string& why, double timeout) {
    if (cmd.size() < 3) {
        why = "no output root in the command";
        return RunRecord::no_plan;
    }
    const std::string root = cmd[2];
    const DiskPlan plan = disk_plan(cmd, AfterSteps{}, timeout);
    if (!plan.error.empty()) {
        why = "the program gave no plan of its files (" + plan.error + ")";
        return RunRecord::no_plan;
    }
    json::object files;
    for (const auto& f : plan.files) {
        if (f.step != "run") continue;
        const FileStamp st = file_stamp(f.path);
        const std::string sfx = fs::path(f.path).filename().generic_string().substr(fs::path(root).filename().generic_string().size() + 1);
        if (!st.ok()) {
            if (!f.sure) continue;                      // a file the plan was not sure of (caustic strata, ...)
            why = "'" + f.path + "' is missing";
            return RunRecord::mismatch;
        }
        if (f.sure ? st.size != f.bytes : st.size > f.bytes) {
            why = "'" + f.path + "' holds " + std::to_string(st.size) + " bytes, the run's plan " + std::to_string(f.bytes);
            return RunRecord::mismatch;
        }
        files[sfx] = stamp_object(st);
    }
    json::object run;
    run["program"] = fs::path(cmd[0]).filename().generic_string();
    json::object bin = stamp_object(file_stamp(cmd[0]));
    bin["path"] = canonical_path(cmd[0]);
    run["binary"] = bin;
    run["arguments"] = record_arguments(cmd);
    run["velocity_gradient"] = plan.gradient;           // (LAMINA_FACE_GRADIENT decides it too, which is no argument)
    run["inputs"] = input_stamps(cmd);
    run["finished"] = now_text();
    run["files"] = files;
    set_manifest_section(root, "run", run);
    return RunRecord::recorded;
}

// the arguments without the extras lamina run adds for MEAN_FIELD_EXTRA, where the flag marks them as its own
static json::array without_driver_extras(const json::array& a, bool& had) {
    had = false;
    for (const auto& v : a)
        if (v.is_string() && v.as_string() == "--exact-extras-cpu-only") had = true;
    if (!had) return a;
    json::array out;
    for (const auto& v : a)
        if (!(v.is_string() && (v.as_string() == "--exact-extras-cpu-only" || v.as_string() == "momentum_a" ||
                                v.as_string() == "densityGradient_a")))
            out.push_back(v);
    return out;
}

// the arguments that decide the grids: without the split into partitions and the paddings, and of a smooth-sheet run not
// where it keeps its sheet
static json::array deciding(const json::array& a) {
    std::vector<std::string> aside = {"--partition", "--max-concurrent", "--padding", "--ps-lagrangian-padding"};
    if (std::any_of(a.begin(), a.end(), [](const json::value& v) { return v == "smooth"; })) aside.push_back("--tessellation-cache");
    json::array out;
    bool left_out = false;                              // (an option and its values)
    for (const auto& v : a) {
        const std::string word = v.is_string() ? json_str(v) : "";
        if (word.rfind("--", 0) == 0) left_out = std::find(aside.begin(), aside.end(), word) != aside.end();
        if (!left_out) out.push_back(v);
    }
    return out;
}

// What the arguments do not say, from the program's own plan under the variables it reads: the same command now takes the
// velocity gradient another way (LAMINA_FACE_GRADIENT; an older record leaves that to the run's log), or makes a field
// that the recorded run left out with a note. 'lamina meanfield' makes the two exact extras from the grids.
static bool made_otherwise(const std::vector<std::string>& cmd, const json::object& run, std::string& why,
                           const std::function<bool(const std::string&)>& asked = {}) {
    const DiskPlan plan = disk_plan(cmd, AfterSteps{});
    if (!plan.error.empty()) return false;
    const std::string root = cmd[2], name = fs::path(root).filename().generic_string();
    const json::value* rec = run.if_contains("velocity_gradient");
    const std::string ran = rec && rec->is_string() ? std::string(rec->as_string()) : runlog::parse_runlog(root + ".runlog").header_gradient;
    if (!ran.empty() && ran != "none" && plan.gradient != "none" && ran != plan.gradient) {
        why = "the velocity gradient of that run is " + ran + ", of this one " + plan.gradient;
        return true;
    }
    for (const auto& f : plan.files) {
        const std::string sfx = f.path.substr(root.size() + 1);
        if (!f.sure || run.at("files").as_object().contains(sfx) || sfx == "a_momentum" || sfx == "a_denGrad" || (asked && !asked(sfx)))
            continue;
        why = "that run left out '" + name + "." + sfx + "'";
        return true;
    }
    return false;
}

static bool record_holds(const std::vector<std::string>& cmd, std::string& why, bool loose, bool& record_had) {
    record_had = false;
    if (cmd.size() < 3) {
        why = "no output root in the command";
        return false;
    }
    const std::string root = cmd[2];
    const auto run = manifest_section(root, "run");
    if (!run) {
        why = "no run record";
        return false;
    }
    const json::array want = deciding(record_arguments(cmd));
    bool same = false;
    if (run->contains("arguments") && run->at("arguments").is_array()) {
        const json::array ran = deciding(run->at("arguments").as_array());
        same = ran == want;
        bool want_had = false;
        if (!same && loose) same = without_driver_extras(ran, record_had) == without_driver_extras(want, want_had);
    }
    if (!same) {
        why = "the run's options differ";
        return false;
    }
    if (!run->contains("binary") || !stamp_holds(cmd[0], run->at("binary"))) {
        why = "the program was rebuilt";
        return false;
    }
    if (!run->contains("inputs") || !run->at("inputs").is_object()) {
        why = "the record keeps no stamps of the run's inputs (it is older than them)";
        return false;
    }
    for (const auto& kv : run->at("inputs").as_object())
        if (!stamp_holds(std::string(kv.key()), kv.value())) {
            why = "the input '" + std::string(kv.key()) + "' changed or is gone";
            return false;
        }
    if (input_stamps(cmd).size() != run->at("inputs").as_object().size()) {
        why = "the run reads other files";
        return false;
    }
    if (!run->contains("files") || !run->at("files").is_object() || run->at("files").as_object().empty()) {
        why = "the record lists no files";
        return false;
    }
    for (const auto& kv : run->at("files").as_object())
        if (!stamp_holds(root + "." + std::string(kv.key()), kv.value())) {
            why = "'" + fs::path(root).filename().generic_string() + "." + std::string(kv.key()) + "' changed or is gone";
            return false;
        }
    return !made_otherwise(cmd, *run, why);
}

bool run_record_holds(const std::vector<std::string>& cmd, std::string& why) {
    bool had = false;
    return record_holds(cmd, why, false, had);
}

bool run_record_holds_but_extras(const std::vector<std::string>& cmd, std::string& why, bool& record_had) {
    return record_holds(cmd, why, true, record_had);
}

bool recorded_run_differs(const std::string& root, const std::string& program, const std::function<bool(const std::string&)>& asked,
                          std::string& why) {
    const auto run = manifest_section(root, "run");
    if (!run || !run->contains("binary") || !stamp_holds(program, run->at("binary"))) return false;
    const json::value *args = run->if_contains("arguments"), *files = run->if_contains("files");
    if (!args || !args->is_array() || !files || !files->is_object()) return false;
    std::vector<std::string> cmd{program};
    for (const auto& a : args->as_array()) cmd.push_back(json_str(a));
    if (cmd.size() < 3) return false;
    cmd[2] = root;                                     // (the output may lie elsewhere now)
    return made_otherwise(cmd, *run, why, asked);
}

int run_manifest(int argc, char** argv) {
    const std::string usage =
        "usage: lamina manifest <output root>                      the output's manifest (and the old stamps it reads)\n"
        "       lamina manifest record-run -- <program> <input> <output root> <options...>\n"
        "                                  record a run that ended well (its files checked against --list-outputs)\n"
        "       lamina manifest check-run -- <program> <input> <output root> <options...>\n"
        "                                  exit 0 when the run record still holds for this command (RUN-RECORD-HOLDS)\n";
    if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        std::cout << usage;
        return argc < 2 ? 2 : 0;
    }
    const std::string what = argv[1];
    if (what == "record-run" || what == "check-run") {
        int i = 2;
        if (i < argc && std::string(argv[i]) == "--") ++i;
        std::vector<std::string> cmd(argv + i, argv + argc);
        std::string why;
        if (what == "record-run") {
            const RunRecord r = record_run(cmd, why);
            if (r == RunRecord::recorded) {
                std::cout << "RUN-RECORDED " << manifest_path(cmd[2]) << "\n";
                return 0;
            }
            std::cerr << "lamina manifest record-run: not recorded: " << why << "\n";
            return r == RunRecord::no_plan ? 3 : 1;
        }
        if (run_record_holds(cmd, why)) {
            std::cout << "RUN-RECORD-HOLDS\n";
            return 0;
        }
        std::cout << "RUN-RECORD-STALE " << why << "\n";
        return 1;
    }
    std::string root = what;
    while (root.size() > 1 && root.back() == '/') root.pop_back();
    json::object m = read_manifest(root).value_or(json::object{});
    // the old stamps an output without those sections still has
    if (!m.contains("meanfield")) {
        for (const char* a : {"a_vel", "vel"}) {
            const std::string vel = root + "." + a;
            if (const auto s = read_json_file(mean_field_old_stamp_path(vel)); s && s->is_object()) {
                json::object o = s->as_object();
                o["(read from)"] = mean_field_old_stamp_path(vel);
                m["meanfield"] = o;
                break;
            }
        }
    }
    json::object coarse = m.contains("coarse") && m.at("coarse").is_object() ? m.at("coarse").as_object() : json::object{};
    std::vector<int> levels;                       // the coarse<L> folders beside the output
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(fs::path(root).parent_path().empty() ? "." : fs::path(root).parent_path(), ec)) {
        const std::string nm = e.path().filename().generic_string();
        if (e.is_directory(ec) && nm.size() > 6 && nm.compare(0, 6, "coarse") == 0 &&
            nm.find_first_not_of("0123456789", 6) == std::string::npos)
            levels.push_back(std::stoi(nm.substr(6)));
    }
    std::sort(levels.rbegin(), levels.rend());
    for (int lv : levels) {
        const std::string key = std::to_string(lv);
        if (coarse_stamp_path(root, lv) == manifest_path(root)) continue;
        if (const auto s = coarse_record(root, lv)) {
            json::object o = *s;
            o["(read from)"] = coarse_own_stamp_path(root, lv);
            coarse[key] = o;
        }
    }
    if (!coarse.empty()) m["coarse"] = coarse;
    if (fs::is_regular_file(bricks_stamp_path(root), ec))
        if (const auto s = bricks_record(root)) {
            json::object o = *s;
            o["(read from)"] = bricks_stamp_path(root);
            m["bricks"] = o;
        }
    if (m.empty()) {
        std::cout << root << ": no manifest and no stamps\n";
        return 1;
    }
    std::cout << py_json_dumps(m, 1) << "\n";
    return 0;
}

}  // namespace lamina
