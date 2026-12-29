// Small pieces every lamina subcommand shares: file stamps, sidecars written as Python's json module writes them,
// flushing a file to the disk itself before a marker says it is there, sizes and durations in words, the snapshot
// header, and the memory and disk that are free.
#pragma once
#include <any>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <string_view>

#include <boost/json.hpp>

#include "../../gb_units.h"

namespace lamina {

namespace json = boost::json;

// What a command cannot do, in the words it ends with: 'lamina <command>: <the words>' and the exit status 1.
struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Work nobody waits for (the Explore tab's searches and passes ahead) on macOS: this thread at the utility QoS class,
// below the user-interactive and default classes a map or a click runs at, still on the performance cores (the
// background class would keep it to the efficiency cores and throttle its reads). Threads it starts afterwards,
// OpenMP's among them, inherit it. Elsewhere nothing. Returns the class before (for restore_thread_qos), or -1
// when nothing changed.
int lower_thread_qos();
void restore_thread_qos(int before);
void default_thread_qos();      // macOS: this thread at the default QoS class (a pass ahead the map now waits for)
// a lamina command started by the app for work ahead (LAMINA_BACKGROUND set): lower_thread_qos() for the process's
// first thread, before any other is started, and a lower priority; lamina uses kBackgroundThreads at most then
void background_process_qos();
constexpr int kBackgroundThreads = 4;

// lamina's cache root: LAMINA_CACHE_DIR, else ~/Library/Caches/lamina (macOS), $XDG_CACHE_HOME/lamina or ~/.cache/lamina
std::string cache_root();
// The folder the Python launcher kept its caches in (~/Library/Caches/DTFE on macOS; $XDG_CACHE_HOME/dtfe, ~/.cache/dtfe
// or ~/.cache/DTFE elsewhere) when it exists, else empty: a cache already built there keeps being used.
std::string legacy_cache_dir();
std::string local_cache_dir();          // that one while it exists, else cache_root()
// The program that makes an estimator's grids ("ps": PS-DTFE, else DTFE) in a precision and dimension, as make builds it
std::string binary_name(const std::string& estimator, const std::string& precision = "single", int dim = 3);
// Names in natural order, their numbers compared as numbers and the rest without case: TNG50 < TNG100 < TNG300
bool sim_less(const std::string& a, const std::string& b);

// A number read from a file (an HDF5 header attribute, say), remembered between calls and app launches: keyed by the
// file's path, size and modification time and 'what' (the reader's own tag, no tabs), so a file read again only once
// it changed. Explore's output list and the Grids tab's redshifts otherwise open every snapshot's HDF5 file once per
// attribute per scan (on a USB disk that may have to wake). $LAMINA_CACHE_DIR/explore/values-v1.tsv, appended to.
// A file that is not there: nullopt, read() not called. read() throws Unread when the
// file cannot be read at the moment (a disk that fails, or that this app has no access to yet): nullopt, nothing remembered.
struct Unread {};
std::optional<double> remembered_value(const std::string& file, const std::string& what,
                                       const std::function<std::optional<double>()>& read, bool hdf5 = true);
// While one lives, remembered_value reads no file on this thread (HDF5 is for one thread at a time; 'hdf5' false: read()
// opens no such file, and is called): what is not remembered yet is nullopt, and missed() is true.
class RememberedOnly {
public:
    RememberedOnly();
    ~RememberedOnly();
    RememberedOnly(const RememberedOnly&) = delete;
    RememberedOnly& operator=(const RememberedOnly&) = delete;
    bool missed() const;
    // the reads that were missed, for HDF5's thread: after them the same questions have their answers
    std::vector<std::function<void()>> missed_reads() const;
    // for a reader with a memory of its own: true while one lives on this thread, and 'read' is one of the missed ('key': once)
    static bool leaves(const std::string& key, std::function<void()> read);
    static bool left();                  // this thread has missed one so far
};
// A question about files whose answer this process keeps ('question' holds all that it hangs on): ask() goes to the disk,
// and its answer is kept, unless a header was left (RememberedOnly). While a thread holds a LastAnswers it gets the answer
// last had, whatever the files are by now, and never goes to the disk; what was never asked is 'unknown', and missed().
// For the window's thread, which has another thread ask again.
class LastAnswers {
public:
    LastAnswers();
    ~LastAnswers();
    LastAnswers(const LastAnswers&) = delete;
    LastAnswers& operator=(const LastAnswers&) = delete;
    bool missed() const;                 // ... since this one was made
private:
    bool was_on_, had_missed_;
};
std::any last_answer_any(const std::string& question, const std::function<std::any()>& ask, const std::any& unknown);
template <class T, class Ask>
T last_answer(const std::string& question, Ask ask, T unknown) {
    return std::any_cast<T>(last_answer_any(question, [&] { return std::any(T(ask())); }, std::any(std::move(unknown))));
}

// (size, mtime in ns) of a file; size -1 when it cannot be read.
struct FileStamp {
    int64_t size = -1, mtime_ns = 0;
    bool ok() const { return size >= 0; }
    bool operator==(const FileStamp& o) const { return size == o.size && mtime_ns == o.mtime_ns; }
};
FileStamp file_stamp(const std::string& path);
// While a thread holds one, the disk is asked once for a file's size and time, its real path, whether it is there and a
// JSON file's text: what one step of the window's thread needs in several places (an output shown, a map asked for)
// costs one question each on a disk that is busy or slow. For a short step that writes none of these files and runs no
// event loop; one inside another shares its answers.
class OneLook {
public:
    OneLook();
    ~OneLook();
    OneLook(const OneLook&) = delete;
    OneLook& operator=(const OneLook&) = delete;
    template <class T, class F>
    static T once(const char* what, const std::string& path, const F& ask) {
        auto* known = answers();
        if (!known) return ask();
        const std::string key = what + path;
        if (const auto it = known->find(key); it != known->end()) return std::any_cast<const T&>(it->second);
        T v = ask();
        known->emplace(key, v);
        return v;
    }

private:
    static std::unordered_map<std::string, std::any>* answers();     // (none: this thread holds no OneLook)
};
// The C++ fileStamp of the programs' caches: '<size>:<mtime seconds>', 'missing' when there is no file.
std::string cache_file_stamp(const std::string& path);
// realpath, as the programs' canonical_path.h; the path as given when it cannot be resolved.
std::string canonical_path(const std::string& path);
// Set a file's access and modification times (ns).
bool set_file_times(const std::string& path, int64_t atime_ns, int64_t mtime_ns);
int64_t file_atime_ns(const std::string& path);

// JSON as Python's json.dumps writes it (ensure_ascii, repr floats, 'indent' spaces; indent < 0: one line with
// ', ' and ': ' separators), and a reader that gives nullopt for a file that is missing or not JSON.
std::string py_float_repr(double v);
void append_py_float(std::string& out, double v);   // py_float_repr, appended to out
std::string py_json_dumps(const json::value& v, int indent = -1);
std::optional<json::value> read_json_file(const std::string& path);
// boost::json::parse as Python's json.loads reads: every number to the nearest double (boost's default parser may
// land an ulp off) and NaN / Infinity accepted
json::parse_options py_json_options();
json::value parse_json(std::string_view text);                           // throws as json::parse
json::value parse_json(std::string_view text, boost::system::error_code& ec);
// Write 'text' to 'path' through '<path>.<tmp_suffix>' and a rename (the old file stays until the new one is whole).
void write_text_atomic(const std::string& path, const std::string& text, const std::string& tmp_suffix = "partial");
void write_text(const std::string& path, const std::string& text);
// Rename the finished file 'tmp' to 'path', over an older one there; on Windows tried again for a second while another
// program (a virus scanner, say) holds one of them. Throws with the file's name and why.
void put_in_place(const std::string& tmp, const std::string& path);
std::string read_text(const std::string& path);           // '' when it cannot be read
// A number of a JSON value (int or double); throws when it is neither.
double json_num(const json::value& v);
int64_t json_int(const json::value& v);
std::string json_str(const json::value& v);

// The bytes written so far on the disk itself (F_FULLFSYNC on macOS, else fsync).
void full_flush(int fd);
void full_flush(FILE* f);
void full_flush_path(const std::string& path);           // a file or a folder, opened read-only

// 1 h 05 min / 3 min 07 s / 12 s
std::string duration_text(double seconds);
std::string fmt_g(double v, int digits = 6);             // printf %.<digits>g
std::string now_text();                                  // 2026-12-15 01:02:03 (local)

// (free_memory.h; sizes in words: gb::memory and gb::disk of gb_units.h)
double available_memory_bytes();                         // what the other programs leave free now (0: unknown)
double physical_memory_bytes();                          // physical memory, or a batch job's or container's smaller limit
// What a tool holds in memory of a grid of n^dim cells, asked before it reads the grid
struct GridPlan {
    std::string what;               // for the refusal: 'the power spectrum needs'
    int64_t n = 0;
    double per_cell = 0;            // bytes for each cell, at the most
    double beside = 0;              // bytes whatever the cells
    int dim = 3;
};
// The smallest block size k of 1, 2, 4, 8 (dividing n, at most 'most') whose averages, (n / k)^dim cells, fit in 'room' bytes;
// 0 when none does
int blocks_that_fit(const GridPlan& p, double room, int most = 8);
// The same for a tool that has no other way: refuses (std::runtime_error) with the memory needed and available, and 'instead',
// what can be done about it. A tool whose numbers are the grid's own takes no averages (most: 1).
int blocks_or_refuse(const GridPlan& p, double room, int most = 1, const std::string& instead = "");
double free_memory_room();                               // available_memory_bytes(), without a limit when it is unknown
int usable_threads();   // the hardware threads, at most the CPUs a batch job or container allows (machine_limits.h)
double disk_free_bytes(const std::string& path);         // free bytes of the file system holding 'path'
// what a run's optional files (the fast-read copies, a kept tessellation) leave free of their disk: this many bytes, no
// share of it (15% of a 4 TB disk refused every tessellation with 350 GB free)
inline constexpr double kKeepFreeBytes = 100e9;
std::string keep_free_gb();                             // the same as 'lamina bricks --keep-free-gb' takes it
double keep_free_bytes(const std::string& folder);      // of that folder's disk (LAMINA_KEEP_TESS_FREE: a share of it, for tests)
std::string nearest_folder(const std::string& path);     // 'path', or the nearest folder above it that is there
// 'path' with its links followed, of the folders that are there ("": not to be told): what to compare two folders by (macOS's
// temporary folder is behind a link)
std::string real_path(const std::string& path);
bool in_temp_folder(const std::string& path);            // the tests' files, that a test may have changed or removed
bool same_disk(const std::string& a, const std::string& b);     // (of a path not there yet: its nearest folder's)

// where a partitioned run with the output root 'out' keeps its checkpoint, the one that '--resume' reads: beside it, or in
// its '--scratch-dir'
std::string checkpoint_dir(std::string out, std::string scratch);

// HDF5: an attribute of a group of a file (all its values as double; nullopt when absent or unreadable), without
// HDF5's error printing.
std::optional<std::vector<double>> h5_attr(const std::string& file, const std::string& group, const std::string& name);
bool h5_attr_exists(const std::string& file, const std::string& group, const std::string& name);
bool h5_opens(const std::string& file);
// Silence HDF5's automatic error stack printing for the life of the object.
struct H5Quiet {
    H5Quiet();
    ~H5Quiet();
    void* fn_ = nullptr;
    void* data_ = nullptr;
};

// A path as Python's str(pathlib.Path(p)) writes it: repeated '/' and '.' parts dropped, no trailing '/', '.' for ''.
std::string py_path(const std::string& p);
// Path(p).name: the last part, of a folder's path 'a/b/' too ('' of '/' and '.').
std::string name_of(const std::string& p);
std::string expand_user(const std::string& p);            // os.path.expanduser
// A snapshot's number as folders and files are named after it ('050'), -1 when it is none.
int64_t snap_number(const std::string& s);
// What is there, links followed (false too where the look fails).
bool is_file(const std::filesystem::path& p);
bool is_dir(const std::filesystem::path& p);
// The settings file of the DMO run in a folder: dmo.json, or twin.json, its name in runs made before 2027.
std::filesystem::path dmo_settings(const std::filesystem::path& folder);
// A program's file: is_file, and on Windows a program named as on Unix ('DTFE') is its .exe.
bool is_program(const std::string& p);
// The names in a folder in the order the file system lists them (os.scandir), without '.' and '..'; none where it cannot be read.
std::vector<std::string> list_dir(const std::string& folder);

bool ends_with(const std::string& s, const std::string& tail);
bool starts_with(const std::string& s, const std::string& head);
std::string joined(const std::vector<std::string>& v, const std::string& between);

// LAMINA_TIMING=1: each mark() prints the seconds since the last mark to stderr ("timing <what> <s>")
class StageClock {
public:
    StageClock();
    void mark(const char* what);

private:
    bool on_;
    double last_;
};

}  // namespace lamina
