// What earlier runs left on disk, read back from their run logs: the Runs browser's records, the settings and notes
// of each run, time estimates from earlier runs and the likely cause of a failure. The launcher's Python reader
// (tests/reference/gui/results.py) does the same until the Qt app replaces it; tests/py_lamina_runs_test.py holds the two
// to the same answers. 'lamina runs' prints these records.
//
// Text is read as Python reads it there: UTF-8 with U+FFFD for bytes that are not, '\r\n' and '\r' as line ends, and
// Python's whitespace for the ASCII range (space, \t \n \v \f \r and \x1c-\x1f).
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "run_times.h"

namespace lamina::runlog {

namespace json = boost::json;

// The run-log contract's three names: the log of record, the last failed attempt, a run going or killed.
inline const char* const kLogSuffixes[3] = {".runlog", ".runlog.failed", ".runlog.partial"};
// The run log's closing tally of GPU deposit retries (contract G1), by cause.
inline const char* const kGpuRetryCauses[4] = {"innocent", "timeout", "oom", "other"};
// A run going (contract C1): the binary's JSON progress sidecar and the drivers' lock directory; a killed partitioned
// run's checkpoint directory (K2), which the next run of the same job resumes from.
inline constexpr const char* kProgressSuffix = ".runlog.progress";
inline constexpr const char* kLockSuffix = ".runlog.lock";
inline constexpr const char* kCheckpointSuffix = ".runlog.checkpoint";

// ---- text as Python's str and json modules handle it
bool py_space(char c);
std::string py_strip(std::string_view s);
std::vector<std::string> py_split(std::string_view s);         // str.split()
std::vector<std::string> py_splitlines(std::string_view s);    // str.splitlines()
std::string utf8_replace(std::string_view bytes);              // bytes.decode('utf-8', 'replace')
std::string universal_newlines(std::string_view text);         // '\r\n' and '\r' become '\n'
std::optional<double> py_float(const json::value& v);          // float(v); nullopt where Python raises
std::optional<int64_t> py_int(const json::value& v);           // int(v)
std::optional<int64_t> py_int_text(std::string_view s);
std::optional<double> py_float_text(std::string_view s);       // float(s) of a str
std::optional<std::vector<std::string>> shlex_split(std::string_view s);   // nullopt where shlex raises
std::string expand_user(const std::string& p);                 // os.path.expanduser
// a finished run's log '<prefix>.runlog.partial': without colour codes '<prefix>.runlog' (exit 0; a stale .failed goes),
// else '<prefix>.runlog.failed'
void finish_runlog(const std::string& part, int rc);
// a short command's (exit status, stdout), stderr dropped; nullopt when it cannot start or outlasts 'timeout' s
// (killed then). env: 'NAME=value' entries, else this program's environment
std::optional<std::pair<int, std::string>> capture(const std::vector<std::string>& argv, double timeout,
                                                   const std::vector<std::string>* env = nullptr);

// ---- files of a run going, names, durations, progress
bool is_run_file(const std::string& name);
std::string log_prefix(const std::string& name);               // 'ps_output.runlog.failed' -> 'ps_output'
// The names '<prefix>.*' in a folder that are this output's: not those of a longer prefix ('ps_output.v2' beside
// 'ps_output') that has a run log, a manifest or grids of its own
std::vector<std::string> set_files(const std::string& dir, const std::string& prefix);
std::optional<double> parse_duration(std::string_view text);   // '1h 2m 3s' -> seconds
std::string format_duration(std::optional<double> seconds);    // '1 h 05 min' / '3 min 07 s' / '12 s' / '—'
// A time (s since the epoch) in local time, as datetime.fromtimestamp(t).strftime(fmt) writes it.
std::string local_time_text(double t, const char* fmt = "%Y-%m-%d %H:%M");
std::optional<bool> pid_alive(const json::value& pid);         // nullopt: cannot say
std::optional<bool> dtfe_pid_alive(const json::value& pid);    // alive AND a DTFE / PS-DTFE binary
std::optional<json::object> read_progress(const std::string& path);   // the sidecar with 'state' added
std::string progress_text(const json::object* d);
std::string retries_text(int64_t total);
// The device a run's header names in text[pos, endpos): 'cpu', 'gpu' or ''.
std::string read_device(std::string_view text, size_t pos = 0, size_t endpos = std::string_view::npos);

// ---- one output set's record
struct RunRecord {
    std::string path;                      // the log read (the log of record, or the attempt's when there is none)
    std::string sim;                       // '' for a custom-snapshot run
    std::string kind;                      // of the simulation: runs::kind_key ('' with no sim)
    std::optional<int64_t> snap;
    std::string prefix;
    std::string binary;                    // PS-DTFE | DTFE (-2d, -double; '' when unknown)
    std::string command;                   // the RUNNING line
    std::string header_average;            // 'exact' | 'sampled' | ''
    std::string header_gradient;           // 'face' | 'per-tet' | ''
    std::optional<int64_t> header_nsub;
    std::string header_moments;            // 'volume' | 'other' | ''
    std::string header_device;             // 'cpu' | 'gpu' | ''
    std::string header_run_mode;           // 'gentle' | 'balanced' | 'performance' | ''
    std::string build_rev;
    std::optional<std::string> build_time; // local time, ISO 8601 without zone
    std::optional<double> finished;        // the log's modification time (s since the epoch): when the run ended
    int64_t gpu_retries = 0;
    std::vector<std::pair<std::string, int64_t>> gpu_retries_by_cause;
    std::optional<double> wall_seconds, peak_rss_gb, footprint_gb, planned_gb;   // (planned: the program's own figure)
    std::string engine, machine;           // the summary's lines ('' in an older log); these four are not in to_json()
    int64_t particles = 0, points = 0;     // read from the snapshot, and the slice's or point file's (0: not said)
    bool shortened = false;                // resumed, or with tessellations from the cache: no whole run's wall time
    bool ok = false;                       // reached the summary without an ERROR block, in a '.runlog'
    std::vector<std::string> outputs;
    // A later run under this name that left no log of record: 'failed', 'running', 'killed', 'partial' (no process
    // check possible), 'resumable' (failed or killed with its checkpoint kept), '' when none is newer than this log.
    std::string attempt;
    std::optional<std::string> attempt_log;
    std::optional<double> attempt_time;
    std::string attempt_cause;             // diagnose()'s titles for the attempt's log tail
    bool attempt_resume_refused = false;
    int64_t attempt_rewrote = 0;           // outputs modified after this log was
    std::optional<json::object> progress;  // the binary's progress sidecar of a run going

    bool older() const;                    // a RUNNING line and no header 'run mode' line: an older version's log
    bool has(const std::string& flag) const;
    bool exact() const;
    bool face_gradient() const;
    bool volume_weighted() const;
    std::string estimator() const;         // 'ps' | 'dtfe' | ''
    std::string precision() const;         // 'double' | 'single'
    int dim() const;
    std::optional<int64_t> grid() const;
    int64_t partitions() const;
    int64_t partition() const;
    int64_t max_concurrent() const;
    std::optional<int64_t> nsub() const;
    bool gpu() const;
    bool sliced() const;
    std::vector<std::string> fields() const;
    std::string stream_twins() const;      // PS_STREAM_TWINS's words of the run ('': none; 'all': neither flag given)
    std::string density_weighted() const;  // PS_DENSITY_WEIGHTED's, from the fields
    std::string merge() const;
    std::string run_mode() const;
    std::string method() const;            // method_text of its command
    std::string word_after(const std::string& option) const;      // ... and the value of one of its options ('': not given)
    bool smooth() const;                   // made on the smooth sheet
    std::string options_text() const;
    json::object settings() const;         // the Grids-tab settings the run used, as far as its command shows them
    std::string checkpoint_dir() const;
    std::vector<std::string> log_files() const;
    int64_t size_bytes() const;
    json::object to_json() const;          // every field above but kind, and the derived ones
};

// (kind '': of the simulation the log lies in, else as 'sim' says)
RunRecord parse_runlog(const std::string& path, const std::string& sim = "", std::optional<int64_t> snap = {}, const std::string& kind = "");
bool older_log(const std::string& path, size_t nbytes = 65536);
std::vector<std::string> run_inputs(const RunRecord& rec);
std::optional<json::object> custom_settings(const RunRecord& rec);     // the settings file beside the log of a run on a file of one's own
// a void candidate's density grid ('' when none): the first output ending .a_den or .den
std::string density_output(const RunRecord& rec);
// Every run under the data root (<family>/<sim>/snapdir_NNN or <sim>/snapdir_NNN) and in the extra directories, one
// per output prefix with any of the three log names, newest first.
std::vector<RunRecord> scan_runs(const std::string& root, const std::vector<std::string>& extra_dirs = {});
bool void_candidate(const RunRecord& rec);
// a finished 3D run with a velocity grid: the Runs tab's 'Make missing files…' ('lamina meanfield' on it; standard
// DTFE for the optional fields only)
bool meanfield_candidate(const RunRecord& rec);
// a finished 3D run with a density grid: the Runs tab's 'Make missing files…' (lamina coarse and lamina bricks)
bool copies_candidate(const RunRecord& rec);
// its output '<dir>/<prefix>'
std::string output_root(const RunRecord& rec);

using Note = std::pair<std::string, std::string>;     // (level, message)
std::optional<Note> attempt_note(const RunRecord& rec);
std::vector<Note> stale_reasons(const RunRecord& rec);

// How a run is made, as far as it changes its time and memory and nothing else below says it: '--partition' given ('whole'
// box or 'split'; 0: the program chooses), a tessellation cache, and the 'others' options as they stand in the command.
std::string method_text(int64_t partitions, bool tessellation_cache, const std::vector<std::string>& others = {});

struct EstimateQuery {
    std::string sim;                       // '' for a file of one's own
    int64_t grid = 0;
    double particles = 0;                  // 0: as in the last run of 'sim'
    double points = 0;                     // of the slice
    std::string estimator;
    std::optional<bool> gpu;
    bool sliced = false;
    std::string precision = "single";
    int dim = 3;
    std::string run_mode = "performance";  // '' any
    std::optional<bool> exact;
    std::optional<int64_t> nsub;
    std::string method;                    // method_text
    std::vector<std::string> fields;       // in any order; empty: any
};
// What a run of the binary with this command line is looked for as.
EstimateQuery query_of(const std::vector<std::string>& argv, const std::string& run_mode, std::optional<bool> gpu);
// The time and memory of the earlier runs with the same settings, whole and successful (run_times.h says which count).
std::optional<times::Expected> time_estimate(const std::vector<RunRecord>& records, const EstimateQuery& q);
std::optional<double> peak_estimate_gb(const std::vector<RunRecord>& records, const EstimateQuery& q);

struct Diagnosis {
    std::string title, advice;
    std::string action;   // the launcher's button: check_memory, scratch, choose_root, open_data, build, start_over, ''
};
std::vector<Diagnosis> diagnose(std::string_view log, const std::vector<int64_t>& exit_codes = {});

}  // namespace lamina::runlog
