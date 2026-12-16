// This machine now: its free memory and swap, the DTFE / PS-DTFE programs alive on it (wherever they were started:
// a terminal, nohup, the app) and the runs they are, with what their progress sidecars say. The app's 'Running now'
// panel and memory strip. The launcher's Python (tests/reference/gui/runspec.py: dtfe_processes, running_now, progress_files,
// memory_status, memory_text, parse_run_args) does the same until the Qt app replaces it;
// tests/py_lamina_machine_test.py holds the two to the same answers. 'lamina runs now' prints them.
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "runlog.h"

namespace lamina::machine {

namespace json = boost::json;

// One DTFE binary alive here: pid, program name (as pgrep lists it) and resident memory in GB (nullopt: ps could
// not say).
struct Process {
    int64_t pid = 0;
    std::string name;
    std::optional<double> gb;
};

// The DTFE / PS-DTFE binaries alive, classified: 'runs' compute and occupy the machine, 'servers' are tessellation
// (query) servers holding memory. Memory checks ('--auto-tune-report') and the app's own exact zoom ('own': a child
// of 'me' writing into a 'dtfe-zoom-*/zoom' folder) are neither. me = this process's pid by default.
struct Processes {
    std::vector<Process> runs, servers;
};
Processes dtfe_processes(double max_age = 2.0, std::optional<int64_t> me = std::nullopt);
void forget_processes();          // drop the cached classification
// What a binary with this parent and command line is: 'run', 'server', 'report' or 'own'.
std::string process_kind(int64_t ppid, const std::string& args, int64_t me);

// What a DTFE / PS-DTFE command line says about its run ('' / nullopt where it does not say). sim = the folder
// above 'snapdir_NNN' (the TNG layout); exe = the program's file name.
struct RunArgs {
    std::string exe, input, output, sim;
    std::optional<int64_t> snap;
};
RunArgs parse_run_args(const std::string& args);
std::optional<double> etime_seconds(const std::string& text);    // ps's '[[dd-]hh:]mm:ss'

// One run going on this machine, or one whose process died and left its progress sidecar.
struct RunningEntry {
    json::value pid;                       // the binary's pid; a died run's: the sidecar's 'pid' as written
    std::string name;                      // the program ('' for a died run)
    std::optional<double> gb;              // resident memory (ps)
    json::value elapsed_s;                 // ps's elapsed time; a died run's: the sidecar's 'elapsed_s'
    std::string sim, output;
    std::optional<int64_t> snap;
    std::optional<json::object> progress;  // the sidecar (runlog::read_progress), nullopt when none
    std::string state;                     // 'running' or 'died'
    json::object to_json() const;
};
std::vector<RunningEntry> running_now(const std::vector<std::string>& progress_files, const Processes& procs);

// The 'Running now' table: its columns, one entry's texts (runs_view.running_cells) and the note under it.
inline const char* const kRunningColumns[] = {"Simulation", "Snap", "Program", "pid", "Phase", "Done", "ETA",
                                              "Memory", "Elapsed", "State"};
std::vector<std::string> running_cells(const RunningEntry& e);
std::string running_note(const std::vector<RunningEntry>& entries);
// str(v) of a JSON value as Python prints the parsed value ('None', 'True', 1.0, ...)
std::string py_str(const json::value& v);

// Every progress sidecar under the data root's snapshot folders (per-family and flat layout) and in the custom
// output folders, sorted as pathlib sorts paths.
std::vector<std::string> progress_files(const std::string& data_root, const std::vector<std::string>& extra_dirs = {});

// Free memory and swap in GB (nullopt where the OS will not say). $LAMINA_FREE_GB stands in for the free memory.
struct Memory {
    std::optional<double> free_gb, swap_used_gb, swap_total_gb;
    json::object to_json() const;
};
Memory memory_status();
// The status strip: 'free 31.2 GB · swap 1.4 of 4.0 GB · PS-DTFE pid 812, 37.1 GB'.
std::string memory_text(const Memory& mem, const Processes* procs = nullptr);

json::object processes_json(const Processes& p);

}  // namespace lamina::machine
