// lamina stack: a STACK of image planes through the whole box (or a slab or window of it), written as raw float32 /
// uint16 / uint8 files that dtfelib.pointstack.PointStack and the launcher's Explore read, with the TNG runs' options
// (--ps-vertex-mass, the simulation's initial positions, --padding 50, --periodic). Two methods:
//
//   --method point (the default): the phase-space fields at every pixel centre of 'slices' parallel planes, one plane per
//       request to the query server (PS-DTFE '--serve'): the same point evaluation as the pipeline's '--sample-points'
//       image plane, for a whole volume.
//   --method exact: every pixel is the EXACT AVERAGE of the field over its cell (the Exact deposit of the '_a' grids), the
//       cells of a virtual nu x nv x slices grid over the box, by windowed PS-DTFE runs of a few slices each over the
//       same tessellation cache.
//
// Resumable: every finished slice is flushed to disk and marked in 'done.u8' before the next one starts; the same command
// goes on at the first unfinished slice, also of a stack that the Python pointeval_stack.py started. A stack folder that
// exists with another geometry, method or other fields is never overwritten: the run refuses (exit 3) and names the
// difference. Once the stack is complete, its void catalogue is built ('lamina voids <stack>').
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include "../posix_compat.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <thread>

#include "cli.h"
#include "fieldset.h"
#include "jobs.h"
#include "numpy_ops.h"
#include "pointstack.h"
#include "proc.h"
#include "tess_cache.h"
#include "query_client.h"
#include "tools.h"
#include "util.h"
#include "../env_knobs.h"

extern char** environ;

namespace fs = std::filesystem;

namespace lamina {

namespace {

const char* const kIcsName = "combined_ics.hdf5";
constexpr double kPsPadding = 50.0;            // lamina run ps's PADDING default: the production runs' value
constexpr int kRefused = 3;                     // exit status: the folder holds another stack
// --estimate: memory of a request per point (server records + finalize outputs + both sides' request and reply arrays)
constexpr int64_t kRecBytes[2] = {46, 118};     // one stream's packed record, without / with the velocity gradient
constexpr int64_t kPointBytes = 24 + 88 + 24 + 88;
// --method exact: the program's peak memory per WINDOW cell for each stored field (density with the stream counts,
// then what each other field adds), measured on 17 Dec 2026 from the peak RSS of CPU runs of 8 and 24 slices with
// '--ps-no-diagnostics' (the window cropped per partition, 3 partitions in flight; the 10 Dec model booked 2-4x
// more); the run books 25% more. A run's slices: as many as fit in kExactMemoryShare of the memory, and in
// kExactAvailableShare of what the other programs leave free when the stack starts, at most kExactMaxSlicesPerRun
// (bigger runs load each partition for more slices: 32 slices of 1024^2 took 1.56x less time than four runs of 8)
const std::map<std::string, int64_t> kExactCellBytes{{"density", 24}, {"streams", 0}, {"caustic", 6},
                                                     {"velocity", 46}, {"dispTrace", 115}, {"velDiv", 262}};
constexpr double kExactMemoryShare = 0.45, kExactAvailableShare = 0.75;
constexpr int64_t kExactMaxSlicesPerRun = 128;
// --method exact: partitions in flight per run, what the program's memory gate books for each once they all come from
// the cache (LAMINA_CACHED_PARTITION_GB), and the RAM where an early-finished partition waits for the ordered merge
constexpr int kExactMaxConcurrent = 3;
constexpr double kExactCachedPartitionGb = 6.0;
constexpr double kExactMergeParkGb = 8.0;
// --method exact in one sweep: the memory the program may take, of the machine's and of what is free when it starts
constexpr double kSweepMemoryShare = 0.7, kSweepAvailableShare = 0.85;
constexpr double kSweepParticleBytes = 76.;   // (PS-DTFE's particle and its place in the bins)
const char* const kExactGpuSplit = "share";
const char* const kExactGpuShare = "0.4";
const char* const kFavorDefault = "accuracy";
constexpr int64_t kNuDefault = 4096, kSlicesDefault = 512;
constexpr double kExactGpuTetShare = 0.35;

// --method exact: field -> (the program's '--field' values and switches, the file it writes, the redshift exponent of
// the velocity unit; 0 = none)
struct ExactSource {
    std::vector<std::string> opts;
    std::string suffix;
    double exp;
};
const std::map<std::string, ExactSource>& exact_sources() {
    static const std::map<std::string, ExactSource> m{
        {"density", {{}, "a_den", 0.0}},
        {"streams", {{}, "a_streams", 0.0}},
        {"caustic", {{"--ps-caustics"}, "causticClass", 0.0}},
        {"velocity", {{"velocity_a"}, "a_vel", 0.5}},
        {"dispTrace", {{"dispersion_a"}, "a_velDisp", 1.0}},
        {"velDiv", {{"gradient_a", "--face-gradient", "--ps-no-mass-flux", "--ps-no-stream-average"}, "a_velGrad", 0.5}},
    };
    return m;
}

const std::vector<std::string> kDefaultFields{"density", "streams", "caustic"};

int64_t streams_cap() {
    int64_t cap = kStreamsMax;
    if (const char* e = ::Env::value("LAMINA_STACK_STREAMS_CAP")) {
        try {
            cap = std::min<int64_t>(cap, std::stoll(e));
        } catch (...) {
        }
    }
    return cap;
}

// ---------------------------------------------------------------------------------------------- small formatting
std::string f(const char* fmt, double v) {
    char b[64];
    std::snprintf(b, sizeof b, fmt, v);
    return b;
}
std::string g(double v) { return f("%g", v); }

// Python's f"{n:,}"
std::string commas(int64_t n) {
    std::string s = std::to_string(n < 0 ? -n : n), out;
    for (size_t i = 0; i < s.size(); i++) {
        if (i && (s.size() - i) % 3 == 0) out += ',';
        out += s[i];
    }
    return n < 0 ? "-" + out : out;
}

std::string hhmm_in(double seconds) {
    const std::time_t t = std::time(nullptr) + std::time_t(seconds);
    std::tm tm {};
    localtime_r(&t, &tm);
    char b[16];
    std::strftime(b, sizeof b, "%H:%M", &tm);
    return b;
}

// Python's str() of a string inside repr()
std::string py_str_repr(const std::string& s) {
    const char q = s.find('\'') != std::string::npos && s.find('"') == std::string::npos ? '"' : '\'';
    std::string out(1, q);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == (unsigned char)q) out += std::string("\\") + char(q);
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 32 || c == 127) {
            char h[8];
            std::snprintf(h, sizeof h, "\\x%02x", c);
            out += h;
        } else out += char(c);
    }
    return out + q;
}

std::string py_repr(const json::value& v) {
    switch (v.kind()) {
        case json::kind::null: return "None";
        case json::kind::bool_: return v.get_bool() ? "True" : "False";
        case json::kind::int64: return std::to_string(v.get_int64());
        case json::kind::uint64: return std::to_string(v.get_uint64());
        case json::kind::double_: return py_float_repr(v.get_double());
        case json::kind::string: return py_str_repr(std::string(v.get_string()));
        case json::kind::array: {
            std::string s = "[";
            bool first = true;
            for (const auto& e : v.get_array()) {
                s += (first ? "" : ", ") + py_repr(e);
                first = false;
            }
            return s + "]";
        }
        case json::kind::object: {
            std::string s = "{";
            bool first = true;
            for (const auto& kv : v.get_object()) {
                s += (first ? "" : ", ") + py_str_repr(std::string(kv.key())) + ": " + py_repr(kv.value());
                first = false;
            }
            return s + "}";
        }
    }
    return "?";
}

bool is_number(const json::value& v) { return v.is_int64() || v.is_uint64() || v.is_double() || v.is_bool(); }
double as_double(const json::value& v) {
    if (v.is_bool()) return v.get_bool() ? 1.0 : 0.0;
    return json_num(v);
}

// Python's == of two JSON values (1 == 1.0, lists element by element)
bool py_equal(const json::value& a, const json::value& b) {
    if (is_number(a) && is_number(b)) return as_double(a) == as_double(b);
    if (a.kind() != b.kind()) return false;
    if (a.is_array()) {
        const auto &x = a.get_array(), &y = b.get_array();
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); i++)
            if (!py_equal(x[i], y[i])) return false;
        return true;
    }
    if (a.is_object()) {
        const auto &x = a.get_object(), &y = b.get_object();
        if (x.size() != y.size()) return false;
        for (const auto& kv : x) {
            auto it = y.find(kv.key());
            if (it == y.end() || !py_equal(kv.value(), it->value())) return false;
        }
        return true;
    }
    return a == b;
}

// ---------------------------------------------------------------------------------------------- paths
std::string expanduser(const std::string& p) {
    if (p == "~" || starts_with(p, "~/")) {
        if (const char* h = std::getenv("HOME")) return std::string(h) + p.substr(1);
    }
    return p;
}

std::string path_join(const std::string& a, const std::string& b) { return py_path(a + "/" + b); }

// Python's Path.parent / Path.name
std::string path_parent(const std::string& p0) {
    const std::string p = py_path(p0);
    const size_t s = p.rfind('/');
    if (s == std::string::npos) return ".";
    if (s == 0) return "/";
    if (p == "//") return p;
    return p.substr(0, s);
}
std::string path_name(const std::string& p0) {
    const std::string p = py_path(p0);
    const size_t s = p.rfind('/');
    const std::string n = s == std::string::npos ? p : p.substr(s + 1);
    return n == "." ? "" : n;
}

bool is_file(const std::string& p) {
    struct stat st {};
#ifdef _WIN32
    // (a program named as on Unix, 'PS-DTFE', is its .exe there)
    if (!(stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) && stat((p + ".exe").c_str(), &st) == 0) return S_ISREG(st.st_mode);
#endif
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
bool is_dir(const std::string& p) {
    struct stat st {};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool exists(const std::string& p) {
    struct stat st {};
    return stat(p.c_str(), &st) == 0;
}

std::string repo_root() {
    const std::string self = self_exe_path();
    return self.empty() ? "." : fs::path(self).parent_path().generic_string();
}

// sys.exit("message"): the message on stderr, status 1
struct Exit : std::runtime_error {
    int code;
    Exit(const std::string& m, int c = 1) : std::runtime_error(m), code(c) {}
};
[[noreturn]] void die(const std::string& m) { throw Exit(m); }

// ---------------------------------------------------------------------------------------------- the options
struct Args {
    std::string sim, combined, ics, axis = "z", out, cache, run_mode = "performance", favor, gpu_split, gpu_share, binary;
    std::string method = "point";
    std::optional<int> snap, grid, nu, slices;
    double mpc_unit = 1000.0, cached_partition_gb = kExactCachedPartitionGb, gpu_tet_share = kExactGpuTetShare,
           padding = kPsPadding;
    std::vector<double> range, window;
    std::vector<std::string> fields = kDefaultFields;
    int partition = 0, slices_per_run = 0, max_concurrent = kExactMaxConcurrent, rows_per_request = 0, max_slices = 0;
    bool estimate = false, no_vertex_mass = false, no_caffeinate = false, no_voids = false, ics_given = false;
    bool no_flat_mesh = false, no_sweep = false;
};

// ---------------------------------------------------------------------------------------------- the log
class Log {
public:
    explicit Log(const std::string& path) {
        if (!path.empty()) f_ = std::fopen(path.c_str(), "a");
    }
    ~Log() {
        if (f_) std::fclose(f_);
    }
    void operator()(const std::string& msg = "") {
        std::cout << msg << std::endl;
        if (f_) {
            std::fprintf(f_, "%s  %s\n", now_text().c_str(), msg.c_str());
            std::fflush(f_);
        }
    }

private:
    FILE* f_ = nullptr;
};

// ---------------------------------------------------------------------------------------------- geometry
struct Header {
    double box = 0, redshift = 0, time = 1;
    int64_t particles = 0;
};

Header read_header(const std::string& combined, double mpc_unit) {
    H5Quiet q;
    Header h;
    auto box = h5_attr(combined, "Header", "BoxSize");
    if (!box || box->empty()) die(combined + ": no Header/BoxSize");
    h.box = (*box)[0] / mpc_unit;
    auto z = h5_attr(combined, "Header", "Redshift");
    h.redshift = z && !z->empty() ? (*z)[0] : 0.0;
    auto t = h5_attr(combined, "Header", "Time");
    h.time = t && !t->empty() ? (*t)[0] : 1.0 / (1.0 + h.redshift);
    auto np = h5_attr(combined, "Header", "NumPart_Total");
    if (!np) np = h5_attr(combined, "Header", "NumPart_ThisFile");
    if (np)
        for (double v : *np) h.particles += int64_t(v);
    return h;
}

struct Geometry {
    std::string axis, u_axis, v_axis;
    double u0, u1, v0, v1, w0, w1;
    int64_t nu, nv, slices;
    std::vector<double> coords;
};

std::pair<int64_t, int64_t> grid_size(const Args& a, double box, double width, double depth) {
    if (a.grid) return {int64_t(std::nearbyint(*a.grid * width / box)), int64_t(std::nearbyint(*a.grid * depth / box))};
    return {a.nu ? *a.nu : kNuDefault, a.slices ? *a.slices : kSlicesDefault};
}

Geometry geometry(const Args& a, double box) {
    const auto ax = plane_axes(a.axis);
    Geometry geo;
    geo.axis = a.axis;
    geo.u_axis = std::string(1, "xyz"[ax[1]]);
    geo.v_axis = std::string(1, "xyz"[ax[2]]);
    if (!a.window.empty()) {
        geo.u0 = a.window[0], geo.u1 = a.window[1], geo.v0 = a.window[2], geo.v1 = a.window[3];
    } else {
        geo.u0 = 0.0, geo.u1 = box, geo.v0 = 0.0, geo.v1 = box;
    }
    if (!a.range.empty()) geo.w0 = a.range[0], geo.w1 = a.range[1];
    else geo.w0 = 0.0, geo.w1 = box;
    if (!(geo.u1 > geo.u0 && geo.v1 > geo.v0 && geo.w1 > geo.w0)) die("an empty --window or --range");
    auto [nu, slices] = grid_size(a, box, geo.u1 - geo.u0, geo.w1 - geo.w0);
    if (nu < 2 || slices < 1)
        die(!a.grid ? "--nu must be at least 2 and --slices at least 1"
                    : "--grid " + std::to_string(*a.grid) +
                          ": the --window or --range holds less than 2 pixels or 1 slice of that grid");
    geo.nu = nu;
    geo.slices = slices;
    geo.nv = std::max<int64_t>(2, int64_t(std::nearbyint(double(nu) * (geo.v1 - geo.v0) / (geo.u1 - geo.u0))));
    geo.coords = centre_coords(geo.w0, geo.w1, geo.slices);
    return geo;
}

// --method exact: the virtual full grid whose cells are the stack's pixels and slabs (x y z), and the stack's offset in it
std::pair<std::array<int64_t, 3>, std::array<int64_t, 3>> exact_grid(const Geometry& geo, double box) {
    const auto ax = plane_axes(geo.axis);
    std::array<int64_t, 3> n{}, c0{};
    struct Span {
        int a;
        double lo, hi;
        int64_t cells;
    };
    // (the order Python's dict of spans takes: w, u, v)
    const Span spans[3] = {{ax[0], geo.w0, geo.w1, geo.slices}, {ax[1], geo.u0, geo.u1, geo.nu}, {ax[2], geo.v0, geo.v1, geo.nv}};
    for (const auto& s : spans) {
        const double d = (s.hi - s.lo) / double(s.cells);
        const double full = box / d, first = s.lo / d;
        if (std::fabs(full - std::nearbyint(full)) > 1e-6 * full ||
            std::fabs(first - std::nearbyint(first)) > 1e-6 * std::max(1.0, full))
            die(std::string("--method exact: the ") + "xyz"[s.a] + " cells (" + std::to_string(s.cells) + " over " + g(s.lo) +
                ".." + g(s.hi) + ") do not tile the box (" + g(box) + "): choose a --window / --range whose width is a " +
                "whole number of cells of a grid over the box, starting on one of its cell edges");
        n[size_t(s.a)] = int64_t(std::nearbyint(full));
        c0[size_t(s.a)] = int64_t(std::nearbyint(first));
    }
    return {n, c0};
}

int64_t exact_cell_bytes(const std::vector<std::string>& fields) {
    int64_t b = kExactCellBytes.at("density");
    for (const auto& n : fields)
        if (n != "density") b += kExactCellBytes.at(n);
    return b;
}

// What the stack tool itself holds per window cell while the next run computes: one field's slices at a time
// (store_run), the velocity's 12 bytes or 4
int64_t exact_driver_bytes(const std::vector<std::string>& fields) {
    return std::find(fields.begin(), fields.end(), "velocity") != fields.end() ? 12 : 4;
}

// Python's float // float
double py_floordiv(double a, double b) {
    const double mod = std::fmod(a, b);
    double div = (a - mod) / b;
    if (mod != 0.0 && ((b < 0) != (mod < 0))) div -= 1.0;
    double fl = std::floor(div);
    if (div - fl > 0.5) fl += 1.0;
    return fl;
}

int64_t exact_slices_per_run(const Args& a, const std::vector<std::string>& fields, int64_t nu, int64_t nv) {
    if (a.slices_per_run > 0) return a.slices_per_run;
    const double per_slice = double(nu * nv) * (double(exact_cell_bytes(fields)) * 1.25 + double(exact_driver_bytes(fields)));
    double room = kExactMemoryShare * physical_memory_bytes();
    const double avail = available_memory_bytes();
    if (avail > 0) room = std::min(room, kExactAvailableShare * avail);
    const int64_t fit = int64_t(py_floordiv(room, per_slice));
    return std::max<int64_t>(1, std::min<int64_t>(kExactMaxSlicesPerRun, fit));
}

// The partition split already in the tessellation cache for this snapshot (the most complete set), as the launcher's
// exact zoom picks it (tests/reference/gui/grids.py cached_partition_sets), or none.


std::vector<std::vector<int64_t>> runs_of(const std::vector<int64_t>& todo, int64_t k) {
    std::vector<std::vector<int64_t>> out;
    std::vector<int64_t> cur;
    for (int64_t s : todo) {
        if (!cur.empty() && (s != cur.back() + 1 || int64_t(cur.size()) == k)) {
            out.push_back(cur);
            cur.clear();
        }
        cur.push_back(s);
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

std::string favor_text(const Args& a) {
    if (a.favor == "accuracy") return "accuracy (every partition on the CPU, in double: the exact field to the output's rounding)";
    return "speed (GPU split " + a.gpu_split + (a.gpu_split == "share" ? ", share " + a.gpu_share : "") +
           "; --favor accuracy keeps the CPU alone)";
}

std::string default_cache(const std::string& near) {
    if (is_dir(near) && canonical_path(near).find("Mobile Documents") == std::string::npos && access(near.c_str(), W_OK) == 0)
        return path_join(near, ".dtfe-tessellation-cache");
    return path_join(jobs::local_cache_dir(), "tessellations");     // the old ~/Library/Caches/DTFE while it exists
}

std::string revision() {
    auto out = run_capture({"git", "-C", repo_root(), "describe", "--always", "--dirty"}, 10.0);
    if (!out) return "unknown";
    std::string s = *out;
    s.erase(0, s.find_first_not_of(" \t\r\n"));
    const size_t e = s.find_last_not_of(" \t\r\n");
    s = e == std::string::npos ? "" : s.substr(0, e + 1);
    return s.empty() ? "unknown" : s;
}

// numpy's a.mean(dtype=np.float64) of a float32 array: pairwise sums of the iterator's 8192-element buffers
double np_mean_f32(const float* a, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i += 8192) acc = acc + pairwise_sum<float, double>(a + i, std::min<int64_t>(8192, n - i));
    return acc / double(n);
}

// ---------------------------------------------------------------------------------------------- writing slices
class SliceWriter {
public:
    SliceWriter(const std::string& out, const std::vector<std::string>& fields, const Geometry& geo, size_t todo, Log& log,
                int64_t cap)
        : out_(out), fields_(fields), geo_(geo), log_(log), todo_left_(int64_t(todo)), cap_(cap) {
        for (const auto& n : fields) {
            const StackField* sf = stack_field(n);
            const std::string p = path_join(out, sf->file);
            const int fd = ::open(p.c_str(), O_RDWR | O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": '" + p + "'");
            fds_[n] = fd;
            row_bytes_[n] = geo.nu * sf->comps * sf->item;
        }
        const std::string dp = path_join(out, "done.u8");
        done_fd_ = ::open(dp.c_str(), O_RDWR | O_CLOEXEC);
        if (done_fd_ < 0) throw std::runtime_error("[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": '" + dp + "'");
    }
    ~SliceWriter() { close(); }

    void write_rows(const std::string& name, int64_t k, int64_t r0, const void* data, size_t bytes) {
        const char* p = static_cast<const char*>(data);
        off_t off = off_t((k * geo_.nv + r0) * row_bytes_.at(name));
        while (bytes) {
            const ssize_t w = ::pwrite(fds_.at(name), p, bytes, off);
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("[Errno ") + std::to_string(errno) + "] " + std::strerror(errno));
            }
            p += w;
            off += w;
            bytes -= size_t(w);
        }
    }

    // slice k's stream counts above the cap, exactly: 'local' their flat indices in the slice (nv x nu)
    void write_overflow(int64_t k, const std::vector<std::pair<int64_t, uint64_t>>& local) {
        if (local.empty()) return;
        std::vector<char> rec(local.size() * 12);
        for (size_t i = 0; i < local.size(); i++) {
            const uint64_t idx = uint64_t(k * geo_.nv * geo_.nu + local[i].first);
            const uint32_t v = uint32_t(std::min<uint64_t>(local[i].second, 0xFFFFFFFFull));
            std::memcpy(&rec[i * 12], &idx, 8);
            std::memcpy(&rec[i * 12 + 8], &v, 4);
        }
        open_overflow();
        size_t left = rec.size();
        const char* p = rec.data();
        while (left) {
            const ssize_t w = ::write(over_fd_, p, left);
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("[Errno ") + std::to_string(errno) + "] " + std::strerror(errno));
            }
            p += w;
            left -= size_t(w);
        }
    }

    // a finished slice, for 'finish'
    struct Done {
        int64_t k = 0;
        double mean_den = 0;
        int64_t max_streams = 0, saturated = 0;
    };

    void finish(int64_t k, double seconds, double mean_den, int64_t max_streams, int64_t saturated, const std::string& note = "") {
        finish({Done{k, mean_den, max_streams, saturated}}, seconds, note);
    }

    // several at once, 'seconds' each: one flush of the files for them all
    void finish(const std::vector<Done>& slices, double seconds, const std::string& note = "") {
        for (const auto& kv : fds_) full_flush(kv.second);
        if (over_fd_ >= 0) full_flush(over_fd_);       // (on the disk before 'done' says the slice is written)
        const char one = 1;
        for (const Done& d : slices)
            while (::pwrite(done_fd_, &one, 1, off_t(d.k)) < 0 && errno == EINTR) {
            }
        full_flush(done_fd_);
        for (const Done& d : slices) report(d.k, seconds, d.mean_den, d.max_streams, d.saturated, note);
    }

    // the counts above the cap, appended by another program (run_sweep): flushed with the slices
    void open_overflow() {
        if (over_fd_ >= 0) return;
        const std::string p = path_join(out_, stack_field("streams")->file + ".over");
        over_fd_ = ::open(p.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (over_fd_ < 0) throw std::runtime_error("[Errno " + std::to_string(errno) + "] " + std::strerror(errno) + ": '" + p + "'");
    }

private:
    void report(int64_t k, double seconds, double mean_den, int64_t max_streams, int64_t saturated, const std::string& note) {
        times_.push_back(seconds);
        todo_left_--;
        const size_t from = times_.size() > 10 ? times_.size() - 10 : 0;
        double recent = 0;
        for (size_t i = from; i < times_.size(); i++) recent += times_[i];
        const double eta = double(todo_left_) * recent / double(times_.size() - from);
        std::string line = "slice " + std::to_string(k + 1) + "/" + std::to_string(geo_.slices) + " (" + geo_.axis + " = " +
                           f("%.4f", geo_.coords[size_t(k)]) + "): " + f("%.1f", seconds) + " s" + note + ", mean density " +
                           f("%.3g", mean_den) + ", max streams " + std::to_string(max_streams);
        if (saturated) line += ", " + std::to_string(saturated) + " above " + std::to_string(cap_) + " (exact in the .over file)";
        line += " | " + std::to_string(n_done()) + "/" + std::to_string(geo_.slices) + " written";
        if (todo_left_) line += ", ETA " + duration_text(eta) + " (about " + hhmm_in(eta) + ")";
        log_(line);
    }

public:
    void close() {
        for (auto& kv : fds_)
            if (kv.second >= 0) ::close(kv.second);
        fds_.clear();
        if (over_fd_ >= 0) ::close(over_fd_);
        over_fd_ = -1;
        if (done_fd_ >= 0) ::close(done_fd_);
        done_fd_ = -1;
    }

    void summary() {
        double total = 0;
        for (double t : times_) total += t;
        std::string line = "== " + std::to_string(n_done()) + "/" + std::to_string(geo_.slices) + " slices written in " + out_;
        if (!times_.empty())
            line += "; " + std::to_string(times_.size()) + " this run, " + duration_text(total) + " (" +
                    f("%.1f", total / double(times_.size())) + " s per slice)";
        log_(line);
    }

    int64_t n_done() const {
        std::ifstream in(path_join(out_, "done.u8"), std::ios::binary);
        int64_t n = 0;
        char c;
        while (in.get(c))
            if (c) n++;
        return n;
    }

private:
    std::string out_;
    std::vector<std::string> fields_;
    const Geometry& geo_;
    Log& log_;
    std::map<std::string, int> fds_;
    std::map<std::string, int64_t> row_bytes_;
    int done_fd_ = -1, over_fd_ = -1;
    int64_t todo_left_;
    int64_t cap_;
    std::vector<double> times_;
};

// ---------------------------------------------------------------------------------------------- --method point
std::string find_ps_binary() {
    std::vector<std::string> cands;
    if (const char* d = ::Env::value("LAMINA_BIN_DIR"); d && *d) cands.push_back(path_join(d, "PS-DTFE"));
    cands.push_back(path_join(repo_root(), "PS-DTFE"));
    for (const auto& c : cands)
        if (is_file(c) && access(c.c_str(), X_OK) == 0) return c;   // (Windows: X_OK asks only that it exists)
    const std::string w = which("PS-DTFE");
    if (!w.empty()) return w;
    std::string looked;
    for (const auto& c : cands) looked += c + ", ";
    throw std::runtime_error("cannot find the 'PS-DTFE' executable. Build it ('scripts/install.sh', or 'make PS-DTFE'), or "
                             "point LAMINA_BIN_DIR at the directory holding it. Looked in: " + looked + "and $PATH.");
}

int run_point(const Args& a, const std::string& combined, const std::string& ics, const Header& head, const Geometry& geo,
              const std::vector<std::string>& fields, const std::string& out, const std::string& cache,
              const std::vector<int64_t>& todo, Log& log, int64_t cap) {
    const int64_t nv = geo.nv, nu = geo.nu;
    const bool vel_grad = std::find(fields.begin(), fields.end(), "velDiv") != fields.end();
    auto has = [&](const char* n) { return std::find(fields.begin(), fields.end(), n) != fields.end(); };
    const int64_t rows = 0 < a.rows_per_request && a.rows_per_request < nv ? a.rows_per_request : nv;
    log("   starting the query server on " + path_name(combined) + " (the first start builds every partition into " + cache +
        ") ...");
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
    std::unique_ptr<QueryServer> est;
    double scale = 1.0;
    try {
        QueryServerOptions o;
        o.binary = a.binary.empty() ? find_ps_binary() : canonical_path(expanduser(a.binary));
        o.snapshot = combined;
        o.periodic = true;
        o.mpc_unit = py_float_repr(a.mpc_unit);
        o.lagrangian_input = ics;
        o.caustics = has("caustic");
        o.velocity_gradient = vel_grad;
        o.tessellation_cache = cache;
        o.run_mode = a.run_mode;
        o.padding = g(a.padding);
        o.verbose = 1;
        o.progress = true;
        o.log_path = path_join(out, "server.log");
        if (!a.no_vertex_mass) o.options = {"--ps-vertex-mass"};
        // partitions answered from their flat meshes (written beside the cache the first time): the same values, no
        // reloads between slices; not one of the stack's settings (a stack continues with or without them)
        o.flat_mesh = !a.no_flat_mesh;
        o.partition = a.partition;
        est = std::make_unique<QueryServer>(o);
        // peculiar velocities with the snapshot's scale factor (dtfelib.Estimator: its header's Time, else raw units)
        H5Quiet q;
        auto t = h5_attr(combined, "Header", "Time");
        scale = t && !t->empty() ? (*t)[0] : 1.0;
    } catch (const Interrupted&) {
        log("stopped (Ctrl-C): the finished slices are kept; the same command goes on from the next one");
        return 130;
    } catch (const std::exception& e) {
        log(std::string("!! the query server did not start: ") + e.what());
        log("   its log: " + path_join(out, "server.log"));
        return 1;
    }
    (void)head;
    const std::string parts = est->n_partitions > 1 ? ", " + std::to_string(est->n_partitions) + " partitions (" +
                                                          std::to_string(est->resident) + " held in memory at once)"
                                                    : "";
    log("   server ready in " + duration_text(since(t0)) + ": " + commas(int64_t(est->n_vertices)) + " vertices" + parts);

    const auto ax = plane_axes(a.axis);
    const std::vector<double> u = centre_coords(geo.u0, geo.u1, nu), v = centre_coords(geo.v0, geo.v1, nv);
    const double s = std::sqrt(scale);
    SliceWriter wr(out, fields, geo, todo.size(), log, cap);
    int rc = 0;
    try {
        // one request's stored values, (rows, nu[, 3])
        std::vector<float> den32, vel32, disp32, div32;
        std::vector<uint16_t> st16;
        std::vector<uint8_t> ca8;
        std::vector<double> den64;
        for (int64_t k : todo) {
            const auto t = std::chrono::steady_clock::now();
            const double w = geo.coords[size_t(k)];
            int64_t saturated = 0, max_streams = 0;
            double den_sum = 0.0;
            for (int64_t r0 = 0; r0 < nv; r0 += rows) {
                const int64_t r1 = std::min(nv, r0 + rows), n = (r1 - r0) * nu;
                den64.assign(size_t(n), 0.0);
                den32.assign(size_t(n), 0.f);
                if (has("velocity")) vel32.assign(size_t(3 * n), 0.f);
                if (has("dispTrace")) disp32.assign(size_t(n), 0.f);
                if (vel_grad) div32.assign(size_t(n), 0.f);
                st16.assign(size_t(n), 0);
                ca8.assign(size_t(n), 0);
                std::vector<std::pair<int64_t, uint64_t>> big;
                int64_t req_max = INT64_MIN;
                est->query(
                    uint64_t(n),
                    [&](uint64_t i0, uint64_t c, double* xyz) {
                        for (uint64_t i = 0; i < c; i++) {
                            const int64_t p = int64_t(i0 + i), row = r0 + p / nu, col = p % nu;
                            xyz[3 * i + ax[0]] = w;
                            xyz[3 * i + ax[1]] = u[size_t(col)];
                            xyz[3 * i + ax[2]] = v[size_t(row)];
                        }
                    },
                    [&](ReplyPart part, const void* data, uint64_t i0, uint64_t c) {
                        const double* d = static_cast<const double*>(data);
                        const int32_t* q = static_cast<const int32_t*>(data);
                        switch (part) {
                            case ReplyPart::Density:
                                for (uint64_t i = 0; i < c; i++) {
                                    den64[i0 + i] = d[i];
                                    den32[i0 + i] = float(d[i]);
                                }
                                break;
                            case ReplyPart::Velocity:
                                if (has("velocity"))
                                    for (uint64_t i = 0; i < 3 * c; i++) vel32[3 * i0 + i] = float(scale != 1.0 ? d[i] * s : d[i]);
                                break;
                            case ReplyPart::Dispersion:
                                if (has("dispTrace"))
                                    for (uint64_t i = 0; i < c; i++) {
                                        const double* e = d + 6 * i;
                                        const double x0 = scale != 1.0 ? e[0] * scale : e[0];
                                        const double x3 = scale != 1.0 ? e[3] * scale : e[3];
                                        const double x5 = scale != 1.0 ? e[5] * scale : e[5];
                                        const double tr = (x0 + x3) + x5;
                                        disp32[i0 + i] = float(std::sqrt(std::isnan(tr) ? tr : std::max(tr, 0.0)));
                                    }
                                break;
                            case ReplyPart::Streams:
                                for (uint64_t i = 0; i < c; i++) {
                                    const int64_t sc = q[i];
                                    req_max = std::max(req_max, sc);
                                    st16[i0 + i] = uint16_t(std::min<int64_t>(sc, cap));
                                    if (sc > cap) big.push_back({r0 * nu + int64_t(i0 + i), uint64_t(sc)});
                                }
                                break;
                            case ReplyPart::Caustic:
                                for (uint64_t i = 0; i < c; i++) ca8[i0 + i] = uint8_t(q[i] & 0xFF);
                                break;
                            case ReplyPart::VelocityGradient:
                                if (vel_grad)
                                    for (uint64_t i = 0; i < c; i++) {
                                        const double* e = d + 9 * i;
                                        const double g0 = scale != 1.0 ? e[0] * s : e[0];
                                        const double g4 = scale != 1.0 ? e[4] * s : e[4];
                                        const double g8 = scale != 1.0 ? e[8] * s : e[8];
                                        div32[i0 + i] = float((g0 + g4) + g8);
                                    }
                                break;
                        }
                    });
                if (has("streams")) {
                    wr.write_overflow(k, big);
                    saturated += int64_t(big.size());
                }
                den_sum += pairwise_sum<double, double>(den64.data(), n);
                max_streams = std::max(max_streams, req_max);
                for (const auto& name : fields) {
                    if (name == "density") wr.write_rows(name, k, r0, den32.data(), size_t(n) * 4);
                    else if (name == "streams") wr.write_rows(name, k, r0, st16.data(), size_t(n) * 2);
                    else if (name == "caustic") wr.write_rows(name, k, r0, ca8.data(), size_t(n));
                    else if (name == "velocity") wr.write_rows(name, k, r0, vel32.data(), size_t(n) * 12);
                    else if (name == "dispTrace") wr.write_rows(name, k, r0, disp32.data(), size_t(n) * 4);
                    else if (name == "velDiv") wr.write_rows(name, k, r0, div32.data(), size_t(n) * 4);
                }
            }
            wr.finish(k, since(t), den_sum / double(nv * nu), max_streams, saturated);
        }
    } catch (const Interrupted&) {
        log("stopped (Ctrl-C): the finished slices are kept; the same command goes on from the next one");
        rc = 130;
    } catch (const std::exception& e) {
        log(std::string("!! stopped: ") + e.what());
        log("   the finished slices are kept; the server's log: " + path_join(out, "server.log"));
        rc = 1;
    }
    wr.close();
    try {
        est->close();
    } catch (...) {
    }
    if (rc == 0) wr.summary();
    return rc;
}

// ---------------------------------------------------------------------------------------------- --method exact
// --gpu-split plan: the '--gpu-share list:' value for a run from the previous run's window tetrahedra per partition
std::string plan_gpu_split(const std::map<int64_t, int64_t>& prev, double share, int64_t total) {
    share = std::min(std::max(share, 0.0), 1.0);
    std::vector<std::pair<int64_t, int64_t>> order(prev.begin(), prev.end());
    std::sort(order.begin(), order.end(), [](const auto& x, const auto& y) {
        return x.second != y.second ? x.second > y.second : x.first < y.first;
    });
    double gl = 0, cl = 0;
    std::vector<int64_t> gpu;
    for (const auto& [pi, n] : order) {
        if (share >= 1.0 || (share > 0.0 && gl * (1.0 - share) <= cl * share)) {
            gpu.push_back(pi);
            gl += double(n);
        } else {
            cl += double(n);
        }
    }
    if (share >= 0.5)
        for (int64_t pi = 0; pi < total; pi++)
            if (!prev.count(pi)) gpu.push_back(pi);
    std::sort(gpu.begin(), gpu.end());
    std::string s = "list:";
    for (size_t i = 0; i < gpu.size(); i++) s += (i ? "," : "") + std::to_string(gpu[i]);
    return s;
}

struct DepositTimes {
    char device;
    double seconds;
    std::optional<int64_t> tets;
};

// The program's 'partition deposit seconds' line -> {index: (device, seconds, window tets)}
std::optional<std::map<int64_t, DepositTimes>> parse_gpu_split(const std::string& line) {
    static const std::regex re(R"(partition deposit seconds[^:]*:\s*(.*)$)");
    std::smatch m;
    if (!std::regex_search(line, m, re)) return std::nullopt;
    std::map<int64_t, DepositTimes> out;
    std::istringstream ss(m[1].str());
    std::string tok;
    while (ss >> tok) {
        std::vector<std::string> parts;
        std::stringstream ts(tok);
        std::string p;
        while (std::getline(ts, p, ':')) parts.push_back(p);
        if (!tok.empty() && tok.back() == ':') parts.push_back("");
        if (parts.size() < 2 || parts[0].empty() || !std::all_of(parts[0].begin(), parts[0].end(), ::isdigit)) continue;
        if (parts[1].empty() || (parts[1][0] != 'G' && parts[1][0] != 'C')) continue;
        try {
            DepositTimes d{parts[1][0], std::stod(parts[1].substr(1)), std::nullopt};
            if (parts.size() > 2) d.tets = std::stoll(parts[2]);
            out[std::stoll(parts[0])] = d;
        } catch (...) {
            throw std::runtime_error("could not read the program's line: " + line);
        }
    }
    return out;
}

// Python's json.dumps(..., sort_keys=True): the keys of every object in order
json::value sorted_keys(const json::value& v) {
    if (v.is_object()) {
        std::vector<std::string> keys;
        for (const auto& kv : v.get_object()) keys.emplace_back(kv.key());
        std::sort(keys.begin(), keys.end());
        json::object o;
        for (const auto& k : keys) o[k] = sorted_keys(v.get_object().at(k));
        return o;
    }
    if (v.is_array()) {
        json::array arr;
        for (const auto& e : v.get_array()) arr.push_back(sorted_keys(e));
        return arr;
    }
    return v;
}

std::vector<std::string> exact_command(const Args& a, const std::string& binary, const std::string& combined,
                                       const std::string& ics, const std::string& root, const std::vector<std::string>& fields,
                                       const std::array<int64_t, 3>& vgrid, const std::array<std::array<double, 2>, 3>& window,
                                       const std::optional<std::array<int, 3>>& split, const std::string& cache,
                                       const std::string& gpu_share) {
    std::vector<std::string> grids{"density_a"}, switches;
    for (const auto& n : fields)
        for (const auto& o : exact_sources().at(n).opts) {
            auto& dest = starts_with(o, "--") ? switches : grids;
            if (std::find(dest.begin(), dest.end(), o) == dest.end()) dest.push_back(o);
        }
    std::vector<std::string> cmd{binary, combined, root, "--input-format", "105", "--mpc-unit", py_float_repr(a.mpc_unit), "--grid"};
    for (auto n : vgrid) cmd.push_back(std::to_string(n));
    cmd.insert(cmd.end(), {"--periodic", "--padding", g(a.padding), "--grid-window"});
    for (const auto& pair : window)
        for (double c : pair) cmd.push_back(f("%.12g", c));
    cmd.push_back("--field");
    cmd.insert(cmd.end(), grids.begin(), grids.end());
    cmd.push_back("--exact");
    cmd.insert(cmd.end(), switches.begin(), switches.end());
    // (the stack stores none of the diagnostic grids: the run leaves them out, 8 B a cell less and half the writing)
    cmd.push_back("--ps-no-diagnostics");
    if (!a.no_vertex_mass) cmd.push_back("--ps-vertex-mass");
    if (!ics.empty()) cmd.insert(cmd.end(), {"--ps-lagrangian-input", ics});
    cmd.insert(cmd.end(), {"--run-mode", a.run_mode, "--tessellation-cache", cache});
    if (split) {
        cmd.push_back("--partition");
        for (int v : *split) cmd.push_back(std::to_string(v));
    }
    if (a.max_concurrent > 0) cmd.insert(cmd.end(), {"--max-concurrent", std::to_string(a.max_concurrent)});
    if (!gpu_share.empty()) cmd.insert(cmd.end(), {"--gpu-share", gpu_share});
    cmd.insert(cmd.end(), {"--verbose", "2"});
    return cmd;
}

// One finished PS-DTFE run of the stack: its slices [k0, k1), the grids it wrote ('<root>.<suffix>' over the window's
// 'count' cells, x slowest) and its wall time.
struct ExactRunOut {
    int64_t k0 = 0, k1 = 0;
    std::string root, scratch;
    std::array<int64_t, 3> count{};
    double run_s = 0;
};

// Streams a window grid file in pieces of whole x-planes (at most ~64 MB each) and hands each cell's values to 'cell'
// with the cell's index in the stack's (slice, row, column) order over the run's slices. Float32 or float64 files.
template <class T, class Cell>
void scan_window_file(std::ifstream& in, const std::string& path, const std::array<int64_t, 3>& count, int comps,
                      const std::array<int, 3>& ax, Cell&& cell) {
    const int64_t nu = count[size_t(ax[1])], nv = count[size_t(ax[2])];
    // the stack index's stride along each grid axis: (s nv + j) nu + i, s = c[ax0], i = c[ax1], j = c[ax2]
    int64_t st[3];
    st[ax[0]] = nv * nu;
    st[ax[1]] = 1;
    st[ax[2]] = nu;
    const int64_t plane = count[1] * count[2] * comps;
    const int64_t per_read = std::max<int64_t>(1, (int64_t(64) << 20) / (plane * int64_t(sizeof(T))));
    std::vector<T> buf;
    for (int64_t x0 = 0; x0 < count[0]; x0 += per_read) {
        const int64_t nx = std::min(per_read, count[0] - x0);
        buf.resize(size_t(nx * plane));
        if (!in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size() * sizeof(T))))
            throw std::runtime_error("cannot read " + path);
        const T* r = buf.data();
        for (int64_t x = x0; x < x0 + nx; x++)
            for (int64_t y = 0; y < count[1]; y++) {
                int64_t p = x * st[0] + y * st[1];
                for (int64_t z = 0; z < count[2]; z++, p += st[2], r += comps) cell(p, r);
            }
    }
}

// Opens a window grid of the run: float32 or float64 (by its size), 'comps' values a cell.
std::pair<std::string, bool> open_window_file(const ExactRunOut& r, const std::string& name, std::ifstream& in, int& comps) {
    const ExactSource& src = exact_sources().at(name);
    const std::string path = path_parent(r.root) + "/" + path_name(r.root) + "." + src.suffix;
    comps = src.suffix == "a_vel" ? 3 : src.suffix == "a_velGrad" ? 9 : 1;
    const int64_t cells = r.count[0] * r.count[1] * r.count[2];
    const int64_t n = cells * comps;
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) throw std::runtime_error("[Errno 2] No such file or directory: '" + path + "'");
    const int64_t size = int64_t(st.st_size);
    if (size != 4 * n && size != 8 * n)
        throw std::runtime_error(path_name(path) + " holds " + std::to_string(size) + " bytes, not the window's " +
                                 std::to_string(cells) + " x " + std::to_string(comps) + " values");
    in.open(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    return {path, size == 8 * n};
}

// A window run's field as the stack stores it, (slices, nv, nu[, 3]) in the stack's dtype, the velocities in peculiar
// km/s, into 'out' (null: not stored); the stream counts above 'cap' per slice into 'over' (sorted by their index in the
// slice) and each slice's largest count into 'top'.
template <class T>
void convert_window_file(std::ifstream& in, const std::string& path, const std::string& name,
                         const std::array<int64_t, 3>& count, int comps, const std::array<int, 3>& ax, int64_t cap,
                         float fscale, char* out, std::vector<std::vector<std::pair<int64_t, uint64_t>>>* over,
                         std::vector<uint32_t>* top) {
    const int64_t per = count[size_t(ax[1])] * count[size_t(ax[2])];
    const T sc = T(fscale);
    if (name == "density") {
        float* o = reinterpret_cast<float*>(out);
        scan_window_file<T>(in, path, count, comps, ax, [&](int64_t p, const T* v) { o[p] = float(v[0]); });
    } else if (name == "streams") {
        uint16_t* o = reinterpret_cast<uint16_t*>(out);
        scan_window_file<T>(in, path, count, comps, ax, [&](int64_t p, const T* v) {
            const T r = std::nearbyint(v[0]);
            const double c = std::max(0.0, std::min(double(r), 4294967295.0));
            const uint32_t full = uint32_t(c);
            const int64_t s = p / per;
            if (full > (*top)[size_t(s)]) (*top)[size_t(s)] = full;
            if (int64_t(full) > cap) (*over)[size_t(s)].push_back({p - s * per, full});
            if (o) o[p] = uint16_t(std::min<int64_t>(full, cap));
        });
        for (auto& v : *over) std::sort(v.begin(), v.end());
    } else if (name == "caustic") {
        uint8_t* o = reinterpret_cast<uint8_t*>(out);
        scan_window_file<T>(in, path, count, comps, ax,
                            [&](int64_t p, const T* v) { o[p] = uint8_t(int64_t(std::nearbyint(v[0])) & 0xFF); });
    } else if (name == "velocity") {
        float* o = reinterpret_cast<float*>(out);
        scan_window_file<T>(in, path, count, comps, ax, [&](int64_t p, const T* v) {
            for (int c = 0; c < 3; c++) o[3 * p + c] = float(v[c] * sc);
        });
    } else if (name == "dispTrace") {
        float* o = reinterpret_cast<float*>(out);
        scan_window_file<T>(in, path, count, comps, ax, [&](int64_t p, const T* v) {
            const T x = v[0];
            const T m = std::isnan(x) ? x : std::max(x, T(0));
            o[p] = float(std::sqrt(m * sc));
        });
    } else if (name == "velDiv") {        // the grid's [j*3+i] = dv_j/dx_i: the trace is entries 0, 4, 8
        float* o = reinterpret_cast<float*>(out);
        scan_window_file<T>(in, path, count, comps, ax,
                            [&](int64_t p, const T* v) { o[p] = float(((v[0] + v[4]) + v[8]) * sc); });
    } else {
        throw std::runtime_error("unknown field " + name);
    }
}

// Stores a finished run's slices in the stack: field by field (one field's slices in memory at a time), each slice
// marked done once every field of it is on the disk; then the run's scratch folder goes. Runs beside the next run's
// PS-DTFE (run_exact), so the stack tool's own work hides behind the program's.
void store_run(const ExactRunOut& r, const std::vector<std::string>& fields, const Geometry& geo, double redshift,
               int64_t cap, SliceWriter& wr) {
    const auto ax = plane_axes(geo.axis);
    const int64_t K = r.k1 - r.k0, per = geo.nv * geo.nu;
    auto has = [&](const std::string& n) { return std::find(fields.begin(), fields.end(), n) != fields.end(); };
    std::vector<double> mean(size_t(K), 0.0);
    std::vector<uint32_t> top(size_t(K), 0);
    std::vector<std::vector<std::pair<int64_t, uint64_t>>> over(static_cast<size_t>(K));
    // the stream counts and the density first (every slice's largest count and mean density, stored or not)
    std::vector<std::string> order{"streams", "density"};
    for (const auto& n : fields)
        if (n != "streams" && n != "density") order.push_back(n);
    for (const auto& n : order) {
        const bool store = has(n);
        const StackField* sf = stack_field(n);
        const size_t sb = size_t(per * sf->comps * sf->item);
        std::vector<char> buf;
        if (store || n == "density") buf.resize(sb * size_t(K));
        std::ifstream in;
        int comps = 1;
        const auto [path, dbl] = open_window_file(r, n, in, comps);
        const ExactSource& src = exact_sources().at(n);
        const double scale = src.exp != 0.0 ? std::pow(1.0 / (1.0 + redshift), src.exp) : 1.0;
        char* o = buf.empty() ? nullptr : buf.data();
        if (dbl) convert_window_file<double>(in, path, n, r.count, comps, ax, cap, float(scale), o, &over, &top);
        else convert_window_file<float>(in, path, n, r.count, comps, ax, cap, float(scale), o, &over, &top);
        if (n == "density")
            for (int64_t i = 0; i < K; i++) mean[size_t(i)] = np_mean_f32(reinterpret_cast<const float*>(o) + i * per, per);
        if (store)
            for (int64_t i = 0; i < K; i++) wr.write_rows(n, r.k0 + i, 0, o + size_t(i) * sb, sb);
    }
    for (int64_t i = 0; i < K; i++) {
        int64_t saturated = 0;
        if (has("streams")) {
            wr.write_overflow(r.k0 + i, over[size_t(i)]);
            saturated = int64_t(over[size_t(i)].size());
        }
        wr.finish(r.k0 + i, r.run_s / double(K), mean[size_t(i)], int64_t(top[size_t(i)]), saturated, " (its run's share)");
    }
    std::error_code ec;
    fs::remove_all(r.scratch, ec);
}

// the float size of a PS-DTFE build by its name (jobs binary_name: 'PS-DTFE-double' is the DOUBLE=1 one; '' = the
// repository's single-precision one): the cached tessellations its runs can load (tess_cache.h cached_split)
int binary_real_bytes(const std::string& binary) {
    std::string n = binary.substr(binary.find_last_of("/\\") == std::string::npos ? 0 : binary.find_last_of("/\\") + 1);
    if (ends_with(n, ".exe")) n.resize(n.size() - 4);
    return ends_with(n, "-double") ? 8 : 4;
}

// --method exact in ONE PS-DTFE run ('--ps-stack', src/dtfe/ps_stack_run.cc): it sweeps the box along the stack's axis, writes every
// slice straight into the stack's files and names it on its output; here the slices are flushed, marked done and logged. For the
// density, the stream counts and the caustic classes on the CPU. No value: that program refused (its options, or the memory), or
// this stack asks for more than it makes; the window runs below then make the slices.
bool sweep_wanted(const Args& a, const std::vector<std::string>& fields) {
    if (::Env::tristate("LAMINA_STACK_SWEEP") == 0) return false;
    // (options that name the window runs' own settings ask for the window runs)
    if (a.favor != "accuracy" || a.partition || a.slices_per_run > 0 || a.no_sweep) return false;
    for (const auto& n : fields)
        if (n != "density" && n != "streams" && n != "caustic") return false;
    return true;
}

// (LAMINA_MEM_BUDGET_GB: the app's memory row)
double sweep_room() {
    const double gb = ::Env::real("LAMINA_MEM_BUDGET_GB", 0.0);
    return gb > 0 ? gb * 1e9 : kSweepMemoryShare * physical_memory_bytes();
}

std::optional<int> run_sweep(const Args& a, const std::string& combined, const std::string& ics, int64_t particles, const Geometry& geo,
                             const std::vector<std::string>& fields, const std::string& out, std::vector<int64_t>& todo, Log& log,
                             const std::array<int64_t, 3>& vgrid, const std::array<int64_t, 3>& voff, int64_t cap) {
    const std::string binary = canonical_path(expanduser(a.binary.empty() ? path_join(repo_root(), "PS-DTFE") : a.binary));
    if (!is_file(binary)) return std::nullopt;                      // (run_exact says so)
    const auto ax = plane_axes(geo.axis);
    double room = sweep_room();
    const double avail = available_memory_bytes();
    if (avail > 0) room = std::min(room, kSweepAvailableShare * avail);
    if (double(particles) * kSweepParticleBytes > room) {           // (said here: the program would read them all first)
        log("   the sweep cannot make this stack: it keeps all the particles in memory, " +
            f("%.0f", double(particles) * kSweepParticleBytes / 1e9) + " GB of the " + f("%.0f", room / 1e9) + " GB it may take; runs of a few slices each instead");
        return std::nullopt;
    }
    if (a.max_concurrent != kExactMaxConcurrent || a.cached_partition_gb != kExactCachedPartitionGb)
        log("   --max-concurrent and --cached-partition-gb are for the runs of a few slices each (--window-runs): one sweep does not use them");
    const std::string scratch = path_join(out, ".exact_run");
    if (exists(scratch)) fs::remove_all(scratch);
    fs::create_directory(scratch);
    const std::string request = path_join(scratch, "stack.txt");
    auto has = [&](const char* n) { return std::find(fields.begin(), fields.end(), n) != fields.end(); };
    {
        std::ostringstream r;
        r << "axes " << ax[0] << " " << ax[1] << " " << ax[2] << "\npixels " << geo.nu << " " << geo.nv << "\ncorner "
          << voff[size_t(ax[1])] << " " << voff[size_t(ax[2])] << " " << voff[size_t(ax[0])] << "\n";
        for (const auto& run : runs_of(todo, geo.slices)) r << "slices " << run.front() << " " << run.back() + 1 << "\n";
        for (const char* n : {"density", "streams", "caustic"})
            if (has(n)) r << n << " " << path_join(out, stack_field(n)->file) << "\n";
        if (has("streams")) r << "over " << path_join(out, stack_field("streams")->file) << ".over\ncap " << cap << "\n";
        r << "memory " << f("%.0f", room) << "\n";
        write_text(request, r.str());
    }
    std::vector<std::string> cmd{binary, combined, path_join(scratch, "w"), "--input-format", "105", "--mpc-unit", py_float_repr(a.mpc_unit), "--grid"};
    for (auto n : vgrid) cmd.push_back(std::to_string(n));
    cmd.insert(cmd.end(), {"--periodic", "--padding", g(a.padding), "--field", "density_a", "--exact", "--ps-no-diagnostics"});
    if (has("caustic")) cmd.push_back("--ps-caustics");
    if (!a.no_vertex_mass) cmd.push_back("--ps-vertex-mass");
    if (!ics.empty()) cmd.insert(cmd.end(), {"--ps-lagrangian-input", ics});
    cmd.insert(cmd.end(), {"--run-mode", a.run_mode, "--ps-stack", request, "--verbose", "2"});
    log("   one PS-DTFE run for " + std::to_string(todo.size()) + " slices of the virtual " + std::to_string(vgrid[0]) + " x " +
        std::to_string(vgrid[1]) + " x " + std::to_string(vgrid[2]) + " grid: a sweep of the box along " + geo.axis +
        " (LAMINA_STACK_SWEEP=0 or --window-runs: the runs of a few slices each)");
    FILE* plog = std::fopen(path_join(out, "exact.log").c_str(), "a");
    if (!plog) throw std::runtime_error("cannot open " + path_join(out, "exact.log"));
    std::string joined;
    for (size_t i = 0; i < cmd.size(); i++) joined += (i ? " " : "") + cmd[i];
    std::fprintf(plog, "\n===== %s  %zu slices in one sweep\n%s\n", now_text().c_str(), todo.size(), joined.c_str());
    std::fflush(plog);
    std::vector<std::string> env;
    for (char** e = environ; *e; e++)
        if (std::strncmp(*e, "CLICOLOR_FORCE=", 15) != 0) env.push_back(*e);

    SliceWriter wr(out, fields, geo, todo.size(), log, cap);
    std::set<int64_t> made;
    std::string refused, rss;
    int rc = 0;
    std::unique_ptr<Child> proc;
    try {
        ChildSpec spec;
        spec.argv = cmd;
        spec.env = &env;
        spec.pipe_stdout = true;
        spec.stderr_to_stdout = true;
        proc = std::make_unique<Child>(spec);
        std::vector<SliceWriter::Done> ready;
        auto last = std::chrono::steady_clock::now();
        // the slices named since the last flush, once there are some seconds' worth: a flush of every file costs time
        auto flush = [&](bool all) {
            const auto t = std::chrono::steady_clock::now();
            const double s = std::chrono::duration<double>(t - last).count();
            if (ready.empty() || (!all && s < 5.0 && ready.size() < 64)) return;
            wr.finish(ready, s / double(ready.size()));
            for (const auto& d : ready) made.insert(d.k);
            ready.clear();
            last = t;
        };
        std::string line;
        while (proc->read_line(line)) {
            std::fwrite(line.data(), 1, line.size(), plog);
            long long k, over;
            unsigned long long top;
            double mean;
            if (std::sscanf(line.c_str(), "PS-DTFE stack: slice %lld mean %lf streams %llu over %lld", &k, &mean, &top, &over) == 4) {
                SliceWriter::Done d;
                d.k = k, d.mean_den = mean, d.max_streams = int64_t(top), d.saturated = has("streams") ? over : 0;
                if (d.saturated) wr.open_overflow();
                ready.push_back(d);
                flush(false);
            } else if (starts_with(line, "PS-DTFE stack: refused: ")) {
                refused = line.substr(24);
                while (!refused.empty() && std::isspace(static_cast<unsigned char>(refused.back()))) refused.pop_back();
            } else if (line.find("peak memory (RSS)") != std::string::npos && line.find(':') != std::string::npos) {
                rss = line.substr(line.find(':') + 1);
                rss.erase(0, rss.find_first_not_of(" \t"));
                while (!rss.empty() && std::isspace(static_cast<unsigned char>(rss.back()))) rss.pop_back();
            }
        }
        const int rc_run = proc->wait();
        proc.reset();
        flush(true);
        if (rc_run != 0 && refused.empty())
            throw std::runtime_error("PS-DTFE failed (" + std::to_string(rc_run) + "); its log: " + path_join(out, "exact.log"));
        if (!refused.empty()) log("   the sweep cannot make this stack: " + refused + "; runs of a few slices each instead");
        else if (!rss.empty()) log("   the sweep's peak memory: " + rss);
    } catch (const Interrupted&) {
        log("stopped (Ctrl-C): the finished slices are kept; the same command goes on from the next one");
        rc = 130;
    } catch (const std::exception& e) {
        log(std::string("!! stopped: ") + e.what());
        log("   the finished slices are kept; the program's log: " + path_join(out, "exact.log"));
        rc = 1;
    }
    if (proc && proc->running()) {
        proc->signal(SIGINT);
        if (!proc->wait_for(30.0)) {
            proc->signal(SIGKILL);
            proc->wait_for(30.0);
        }
    }
    wr.close();
    std::fclose(plog);
    std::error_code ec;
    fs::remove_all(scratch, ec);
    todo.erase(std::remove_if(todo.begin(), todo.end(), [&](int64_t k) { return made.count(k) > 0; }), todo.end());
    if (rc == 0 && !refused.empty()) return std::nullopt;
    if (rc == 0) wr.summary();
    return rc;
}

int run_exact(const Args& a, const std::string& combined, const std::string& ics, const Header& head, const Geometry& geo,
              const std::vector<std::string>& fields, const std::string& out, const std::string& cache,
              const std::vector<int64_t>& todo, Log& log, const std::array<int64_t, 3>& vgrid,
              const std::array<int64_t, 3>& voff, int64_t k_run, int64_t cap) {
    const std::string binary = canonical_path(expanduser(a.binary.empty() ? path_join(repo_root(), "PS-DTFE") : a.binary));
    if (!is_file(binary)) {
        log("!! " + binary + " is not built (make PS-DTFE)");
        return 1;
    }
    const std::optional<std::array<int, 3>> split =
        a.partition ? std::optional<std::array<int, 3>>(std::array<int, 3>{a.partition, a.partition, a.partition})
                    : cached_split(cache, combined, ics, binary_real_bytes(binary));
    const auto ax = plane_axes(geo.axis);
    const double d[3] = {head.box / double(vgrid[0]), head.box / double(vgrid[1]), head.box / double(vgrid[2])};
    // two scratch folders: a run writes into one while the stack tool stores the run before it from the other
    const std::string scratches[2] = {path_join(out, ".exact_run"), path_join(out, ".exact_run2")};
    const auto runs = runs_of(todo, k_run);
    log("   " + std::to_string(runs.size()) + " PS-DTFE run(s) of up to " + std::to_string(k_run) + " slices on the virtual " +
        std::to_string(vgrid[0]) + " x " + std::to_string(vgrid[1]) + " x " + std::to_string(vgrid[2]) + " grid, " +
        (split ? "partitions " + std::to_string((*split)[0]) + " x " + std::to_string((*split)[1]) + " x " +
                     std::to_string((*split)[2]) + " from " + cache
               : "the program's partitions (none of this snapshot in " + cache + " yet: the first run builds them)"));
    FILE* plog = std::fopen(path_join(out, "exact.log").c_str(), "a");
    if (!plog) throw std::runtime_error("cannot open " + path_join(out, "exact.log"));
    // the program's environment: ours, without CLICOLOR_FORCE, plus the memory gate's and the merge's settings
    std::vector<std::string> env;
    std::set<std::string> names;
    for (char** e = environ; *e; e++) {
        const std::string kv = *e;
        const std::string k = kv.substr(0, kv.find('='));
        if (k == "CLICOLOR_FORCE") continue;
        env.push_back(kv);
        names.insert(k);
    }
    auto setdefault = [&](const std::string& k, const std::string& v) {
        if (!names.count(k)) {
            env.push_back(k + "=" + v);
            names.insert(k);
        }
    };
    if (a.cached_partition_gb > 0) setdefault("LAMINA_CACHED_PARTITION_GB", g(a.cached_partition_gb));
    log("Favor: " + favor_text(a));
    if (a.max_concurrent != 1) {
        setdefault("LAMINA_MERGE_STAGE_GB", g(kExactMergeParkGb));
        setdefault("LAMINA_MERGE_SPILL", "0");
    }
    // no checkpoints of the merged window: the stack goes on from its last finished run anyway, and each would write
    // the window's grids to the disk once more
    setdefault("LAMINA_CHECKPOINT", "0");
    SliceWriter wr(out, fields, geo, todo.size(), log, cap);
    const std::string split_file = path_join(out, "gpu_split.json");
    json::object splits;
    if (exists(split_file)) {
        auto v = read_json_file(split_file);
        if (v && v->is_object()) splits = v->as_object();
    }
    int rc = 0;
    std::unique_ptr<Child> proc;
    // the run before this one, stored by 'storer' while this one's PS-DTFE works (store_run)
    std::optional<ExactRunOut> pending;
    std::thread storer;
    std::exception_ptr store_err;
    auto store_wait = [&]() {
        if (storer.joinable()) storer.join();
        if (store_err) {
            std::exception_ptr e = store_err;
            store_err = nullptr;
            std::rethrow_exception(e);
        }
    };
    try {
        for (size_t ri = 0; ri < runs.size(); ri++) {
            const auto& run = runs[ri];
            const std::string& scratch = scratches[ri % 2];
            const int64_t k0 = run.front(), k1 = run.back() + 1;
            std::string gpu_share;
            if (a.gpu_split == "share" && !a.gpu_share.empty() && a.gpu_share != "auto") gpu_share = a.gpu_share;
            else if (a.gpu_split == "live") gpu_share = "live";
            else if (a.gpu_split == "plan") {
                // the run just before this one in the stack (its slices end where these begin), if it was kept
                for (const auto& kv : splits) {
                    if (!kv.value().is_object()) continue;
                    const auto& pv = kv.value().get_object();
                    const bool ends_here = pv.contains("k1") && is_number(pv.at("k1")) && as_double(pv.at("k1")) == double(k0);
                    const bool has_tets = pv.contains("tets") && pv.at("tets").is_object() && !pv.at("tets").get_object().empty();
                    if (ends_here && has_tets) {
                        std::map<int64_t, int64_t> prev;
                        for (const auto& t : pv.at("tets").get_object())
                            prev[std::stoll(std::string(t.key()))] = json_int(t.value());
                        gpu_share = plan_gpu_split(prev, a.gpu_tet_share,
                                                   pv.contains("total") ? json_int(pv.at("total")) : 0);
                        break;
                    }
                }
            }
            // Speed with no share of its own (a 'plan' split's first run, '--gpu-share auto'): 'auto' named, since the
            // program keeps an exact deposit on the CPU unless a '--gpu-share' (or '--gpu') asks for the GPU
            if (gpu_share.empty() && a.favor != "accuracy") gpu_share = "auto";
            // the window, its edges inside the cells (the program snaps them outward to the cell edges)
            std::array<std::array<double, 2>, 3> window{};
            std::array<int64_t, 3> count{};
            const std::array<std::pair<int, std::pair<int64_t, int64_t>>, 3> spans{{
                {ax[0], {voff[size_t(ax[0])] + k0, k1 - k0}},
                {ax[1], {voff[size_t(ax[1])], geo.nu}},
                {ax[2], {voff[size_t(ax[2])], geo.nv}},
            }};
            for (const auto& [axis, lc] : spans) {
                const double inset = axis == ax[0] ? 0.25 : 0.5;
                window[size_t(axis)] = {(double(lc.first) + inset) * d[axis], (double(lc.first + lc.second) - inset) * d[axis]};
                count[size_t(axis)] = lc.second;
            }
            if (exists(scratch)) fs::remove_all(scratch);
            fs::create_directory(scratch);
            const std::string root = path_join(scratch, "w");
            const auto cmd = exact_command(a, binary, combined, ics, root, fields, vgrid, window, split, cache, gpu_share);
            std::string joined;
            for (size_t i = 0; i < cmd.size(); i++) joined += (i ? " " : "") + cmd[i];
            std::fprintf(plog, "\n===== %s  slices %lld..%lld of %lld\n%s\n", now_text().c_str(), (long long)(k0 + 1),
                         (long long)k1, (long long)geo.slices, joined.c_str());
            std::fflush(plog);
            const auto t = std::chrono::steady_clock::now();
            ChildSpec spec;
            spec.argv = cmd;
            spec.env = &env;
            spec.pipe_stdout = true;
            spec.stderr_to_stdout = true;
            proc = std::make_unique<Child>(spec);
            if (pending) {
                storer = std::thread([&, r = *pending]() {
                    try {
                        store_run(r, fields, geo, head.redshift, cap, wr);
                    } catch (...) {
                        store_err = std::current_exception();
                    }
                });
                pending.reset();
            }
            std::map<std::string, std::string> notes;
            std::optional<std::map<int64_t, DepositTimes>> parts_split;
            static const std::regex re_parts(R"((\d+) of (\d+) partitions never reach)");
            static const std::regex re_list(R"('--gpu-share (list:[0-9,]*)' replays it)");
            std::string line;
            while (proc->read_line(line)) {
                std::fwrite(line.data(), 1, line.size(), plog);
                std::string ls = line;
                ls.erase(0, ls.find_first_not_of(" \t\r\n\f\v"));
                const size_t e = ls.find_last_not_of(" \t\r\n\f\v");
                ls = e == std::string::npos ? "" : ls.substr(0, e + 1);
                std::smatch m;
                if (ls.find("never reach the window") != std::string::npos) {
                    if (std::regex_search(ls, m, re_parts))
                        notes["parts"] = std::to_string(std::stoll(m[2].str()) - std::stoll(m[1].str())) + " of " + m[2].str() +
                                         " partitions";
                } else if (starts_with(ls, "peak memory (RSS)")) {
                    std::string v = ls.substr(ls.find(':') == std::string::npos ? ls.size() : ls.find(':') + 1);
                    v.erase(0, v.find_first_not_of(" \t"));
                    notes["rss"] = v;
                } else if (ls.find("reading the particles after all") != std::string::npos) {
                    notes["build"] = "partitions not cached: built and cached";
                } else if (ls.find("partition deposit seconds") != std::string::npos) {
                    parts_split = parse_gpu_split(ls);
                } else if (ls.find("replays it") != std::string::npos) {
                    if (std::regex_search(ls, m, re_list)) notes["list"] = m[1].str();
                }
            }
            const int rc_run = proc->wait();
            const double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            proc.reset();
            std::fflush(plog);
            store_wait();
            if (rc_run != 0)
                throw std::runtime_error("PS-DTFE failed (" + std::to_string(rc_run) + ") on slices " + std::to_string(k0 + 1) +
                                         ".." + std::to_string(k1) + "; its log: " + path_join(out, "exact.log"));
            std::string msg = "   run of slices " + std::to_string(k0 + 1) + ".." + std::to_string(k1) + ": " + f("%.1f", run_s) + " s";
            for (const char* k : {"parts", "build"})
                if (notes.count(k)) msg += ", " + notes[k];
            if (notes.count("rss")) msg += ", peak memory " + notes["rss"];
            log(msg);
            if (parts_split && !parts_split->empty()) {
                const auto& ps = *parts_split;
                std::map<int64_t, int64_t> tets;
                for (const auto& [pi, v] : ps)
                    if (v.tets) tets[pi] = *v.tets;
                int64_t n_g = 0, n_all = 0, on_gpu = 0;
                double s_g = 0, s_c = 0;
                for (const auto& [pi, n] : tets) {
                    if (ps.at(pi).device == 'G') n_g += n;
                    n_all += n;
                }
                for (const auto& [pi, v] : ps) {
                    if (v.device == 'G') s_g += v.seconds, on_gpu++;
                    else s_c += v.seconds;
                }
                int64_t total = 0;
                if (notes.count("parts")) {
                    std::smatch m;
                    static const std::regex re_of(R"(of (\d+))");
                    if (std::regex_search(notes["parts"], m, re_of)) total = std::stoll(m[1].str());
                }
                json::object rec;
                rec["k0"] = k0;
                rec["k1"] = k1;
                rec["mode"] = a.gpu_split;
                rec["asked"] = gpu_share;
                rec["list"] = notes.count("list") ? notes["list"] : "";
                rec["total"] = total;
                json::object jt, js;
                for (const auto& [pi, n] : tets) jt[std::to_string(pi)] = n;
                for (const auto& [pi, v] : ps) js[std::to_string(pi)] = v.seconds;
                rec["tets"] = jt;
                rec["seconds"] = js;
                rec["run_s"] = py_round(run_s, 2);
                splits[std::to_string(k0)] = rec;
                write_text_atomic(split_file, py_json_dumps(sorted_keys(splits), 1), "tmp");
                std::string gl = "   GPU split (" + a.gpu_split + (starts_with(gpu_share, "list:") ? ", planned" : "") + "): " +
                                 std::to_string(on_gpu) + " of " + std::to_string(ps.size()) + " partitions on the GPU";
                if (n_all) gl += ", " + f("%.2f", double(n_g) / double(n_all)) + " of the window's tetrahedra";
                gl += "; deposits " + f("%.0f", s_g) + " s GPU, " + f("%.0f", s_c) + " s CPU";
                log(gl);
            }
            pending = ExactRunOut{k0, k1, root, scratch, count, run_s};
        }
        if (pending) {
            const ExactRunOut r = *pending;
            pending.reset();
            store_run(r, fields, geo, head.redshift, cap, wr);
        }
    } catch (const Interrupted&) {
        try {
            store_wait();                       // (the run before is stored: its slices are finished)
        } catch (...) {
        }
        log("stopped (Ctrl-C): the finished slices are kept; the same command goes on from the next one");
        rc = 130;
    } catch (const std::exception& e) {
        try {
            store_wait();
        } catch (const std::exception& e2) {
            log(std::string("!! ") + e2.what());
        }
        log(std::string("!! stopped: ") + e.what());
        log("   the finished slices are kept; the program's log: " + path_join(out, "exact.log"));
        rc = 1;
    }
    if (proc && proc->running()) {          // (a Ctrl-C reached us alone: the program stops too)
        proc->signal(SIGINT);
        if (!proc->wait_for(30.0)) {
            proc->signal(SIGKILL);
            proc->wait_for(30.0);
        }
    }
    wr.close();
    std::fclose(plog);
    for (const auto& sdir : scratches)
        if (exists(sdir)) {
            std::error_code ec;
            fs::remove_all(sdir, ec);
        }
    if (rc == 0) wr.summary();
    return rc;
}

// ---------------------------------------------------------------------------------------------- the void catalogue
// A finished stack's void catalogue ('lamina voids <stack>'; reused when it is there and current). Stacks that are no
// cube of cubic cells hold no catalogue; a failure is logged and leaves the stack as it is.
void stack_voids(const std::string& out, const Geometry& geo, const std::vector<std::string>& fields, Log& log) {
    if (std::find(fields.begin(), fields.end(), "density") == fields.end()) {
        log("   (no void catalogue: the stack holds no density)");
        return;
    }
    const double du = (geo.u1 - geo.u0) / double(geo.nu), dv = (geo.v1 - geo.v0) / double(geo.nv),
                 dw = (geo.w1 - geo.w0) / double(geo.slices);
    if (!(geo.nu == geo.nv && geo.nu == geo.slices) || std::fabs(du - dv) > 1e-9 * du || std::fabs(du - dw) > 1e-9 * du) {
        log("   (no void catalogue: voids need a cube of cubic cells, this stack is " + std::to_string(geo.nu) + " x " +
            std::to_string(geo.nv) + " x " + std::to_string(geo.slices) + ")");
        return;
    }
    const std::string self = self_exe_path();
    if (self.empty()) {
        log("!! no void catalogue: this program cannot find itself; run 'lamina voids " + out + "'");
        return;
    }
    log("== the void catalogue of the finished stack (lamina voids " + out + ")");
    const auto t = std::chrono::steady_clock::now();
    int rc;
    try {
        ChildSpec spec;
        spec.argv = {self, "voids", out};
        Child c(spec);
        rc = c.wait();
    } catch (const Interrupted&) {
        throw;
    } catch (const std::exception& e) {
        log(std::string("!! no void catalogue: ") + e.what());
        return;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    if (rc == 0) log("   void catalogue ready (" + duration_text(secs) + ")");
    else log("!! no void catalogue (lamina voids exited " + std::to_string(rc) + "); the stack is complete: 'lamina voids " +
             out + "' builds it");
}

// ---------------------------------------------------------------------------------------------- main
bool parse_args(int argc, char** argv, Args& a, int& rc) {
    po::options_description opts(
        "lamina stack [options]\n\n"
        "Evaluate a STACK of image planes through the whole box (or a slab or window of it), written as raw arrays with "
        "stack.json and done.u8 (python/dtfelib/pointstack.py and Explore read them). --method point: the fields AT every "
        "pixel centre, through the query server; --method exact: the exact AVERAGE over every pixel's cell, by windowed "
        "PS-DTFE runs. Resumable: the same command goes on at the first unfinished slice. A folder holding another stack is "
        "never overwritten (exit 3). A finished stack's void catalogue is built at the end.\n\n"
        "  LAMINA_SIM=TNG100-3-Dark lamina stack --snap 99 --nu 4096 --slices 512 --estimate\n"
        "  LAMINA_SIM=TNG100-3-Dark lamina stack --snap 99 --method exact --grid 2048\n\nOptions");
    std::string grid_s;
    opts.add_options()("help,h", "this help")
        ("sim", po::value(&a.sim), "simulation under LAMINA_DATA_ROOT (default LAMINA_SIM); needs --snap")
        ("combined", po::value(&a.combined), "an explicit combined_*.hdf5 snapshot instead of --sim/--snap")
        ("snap", po::value<int>(), "snapshot number (with --sim)")
        ("method", po::value(&a.method), "point (the default): the fields AT every pixel centre, through the query server; "
                                         "exact: the exact AVERAGE over every pixel's cell")
        ("ics", po::value(&a.ics), "the initial positions (--ps-lagrangian-input): default the simulation's "
                                   "combined_ics.hdf5 when it exists, else the snapshot's own InitialCoordinates; 'none' "
                                   "for the latter")
        ("mpc-unit", po::value(&a.mpc_unit), "input length units per box unit (default 1000, kpc)")
        ("axis", po::value(&a.axis), "the stack's axis, perpendicular to the slices: x, y or z (default z)")
        ("grid", po::value<int>(), "the whole box as an N^3 grid (N pixels across, one slice per cell along --axis; with "
                                   "--window / --range the pixels and slices inside them). Instead of --nu and --slices")
        ("nu", po::value<int>(), "pixels across a slice (default 4096); square pixels")
        ("slices", po::value<int>(), "slices across --range (default 512)")
        ("range", po::value(&a.range)->multitoken(), "W0 W1: the stack's extent along --axis in box units (default the box)")
        ("window", po::value(&a.window)->multitoken(), "U0 U1 V0 V1: each slice's extent in box units (default the box)")
        ("fields", po::value(&a.fields)->multitoken(), "fields to store (default: density streams caustic; also velocity, "
                                                       "dispTrace, velDiv). Bytes per point: density 4, streams 2 (+12 for "
                                                       "a count above 65535), caustic 1, velocity 12, dispTrace 4, velDiv 4")
        ("out,o", po::value(&a.out), "the stack folder (default <snapdir>/pointeval_stack_<axis><nu>x<slices>, or "
                                     "exact_stack_..., '_sub' added for a --range or --window)")
        ("cache", po::value(&a.cache), "the tessellation cache, a local disk with room (~0.15 KB per vertex; default "
                                       "<snapshot folder>/.dtfe-tessellation-cache, where Explore's Point values and "
                                       "exact zooms look)")
        ("partition", po::value(&a.partition), "partitions per axis (default: the server's choice for the memory; exact: "
                                               "the split already in the cache, else the program's)")
        ("run-mode", po::value(&a.run_mode), "the program's thread budget: gentle, balanced or performance (default)")
        ("slices-per-run", po::value(&a.slices_per_run), "--method exact: slices per PS-DTFE run (default: as many as fit "
                                                         "in 30% of the memory, at most 64)")
        ("max-concurrent", po::value(&a.max_concurrent), "--method exact: partitions in flight per run (default 3; 0 = "
                                                         "the program's own choice)")
        ("cached-partition-gb", po::value(&a.cached_partition_gb), "--method exact: memory booked per cached partition "
                                                                   "in flight (default 6; 0 = the program's own)")
        ("favor", po::value(&a.favor), "--method exact: accuracy (the default: the CPU alone, in double) or speed (the "
                                       "GPU deposits part of each run)")
        ("gpu-split", po::value(&a.gpu_split), "--method exact: share (default), live or plan")
        ("gpu-share", po::value(&a.gpu_share), "--gpu-split share: the program's --gpu-share (default 0.4; 'auto')")
        ("gpu-tet-share", po::value(&a.gpu_tet_share), "--gpu-split plan: the GPU's share of a window's tetrahedra "
                                                       "(default 0.35)")
        ("padding", po::value(&a.padding), "particles copied around each partition, in mean spacings (default 50)")
        ("rows-per-request", po::value(&a.rows_per_request), "split each slice into requests of R rows (default 0: one "
                                                             "request per slice)")
        ("max-slices", po::value(&a.max_slices), "stop after K more slices (a timing test; the next run goes on)")
        ("estimate", po::bool_switch(&a.estimate), "print the pixels, disk and memory this stack needs, then stop")
        ("no-vertex-mass", po::bool_switch(&a.no_vertex_mass), "leave out --ps-vertex-mass")
        ("no-flat-mesh", po::bool_switch(&a.no_flat_mesh), "--method point: reload the partitions' tessellations instead of "
                                                           "mapping their flat meshes (the same values, slower)")
        ("no-caffeinate", po::bool_switch(&a.no_caffeinate), "macOS: let the computer sleep while the run works")
        ("window-runs", po::bool_switch(&a.no_sweep), "--method exact: runs of a few slices each on the tessellation cache, not one "
                                                      "sweep of the box (the default for density, streams and caustic with "
                                                      "--favor accuracy; --partition or --slices-per-run ask for them too)")
        ("no-voids", po::bool_switch(&a.no_voids), "do not build the finished stack's void catalogue")
        ("binary", po::value(&a.binary), "the PS-DTFE binary (default the repository's)");
    po::positional_options_description pos;
    po::variables_map vm;
    if (!cli_parse("stack", argc, argv, opts, pos, vm)) {
        rc = 2;
        return false;
    }
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        rc = 0;
        return false;
    }
    auto error = [&](const std::string& m) {
        std::cerr << "lamina stack: error: " << m << std::endl;
        rc = 2;
        return false;
    };
    if (vm.count("snap")) a.snap = vm["snap"].as<int>();
    if (vm.count("grid")) a.grid = vm["grid"].as<int>();
    if (vm.count("nu")) a.nu = vm["nu"].as<int>();
    if (vm.count("slices")) a.slices = vm["slices"].as<int>();
    a.ics_given = vm.count("ics") > 0;
    if (vm.count("sim") && vm.count("combined")) return error("argument --combined: not allowed with argument --sim");
    if (a.method != "point" && a.method != "exact") return error("argument --method: invalid choice: '" + a.method + "' (choose from 'point', 'exact')");
    if (a.axis != "x" && a.axis != "y" && a.axis != "z") return error("argument --axis: invalid choice: '" + a.axis + "' (choose from 'x', 'y', 'z')");
    if (a.run_mode != "gentle" && a.run_mode != "balanced" && a.run_mode != "performance")
        return error("argument --run-mode: invalid choice: '" + a.run_mode + "' (choose from 'gentle', 'balanced', 'performance')");
    if (!a.favor.empty() && a.favor != "speed" && a.favor != "accuracy")
        return error("argument --favor: invalid choice: '" + a.favor + "' (choose from 'speed', 'accuracy')");
    if (!a.gpu_split.empty() && a.gpu_split != "share" && a.gpu_split != "live" && a.gpu_split != "plan")
        return error("argument --gpu-split: invalid choice: '" + a.gpu_split + "' (choose from 'share', 'live', 'plan')");
    if (vm.count("range") && a.range.size() != 2) return error("argument --range: expected 2 arguments");
    if (vm.count("window") && a.window.size() != 4) return error("argument --window: expected 4 arguments");
    for (const auto& n : a.fields)
        if (!stack_field(n))
            return error("argument --fields: invalid choice: '" + n + "' (choose from 'density', 'streams', 'caustic', "
                         "'velocity', 'dispTrace', 'velDiv')");
    if (a.grid && (a.nu || a.slices)) return error("--grid sets the pixels and the slices: give it instead of --nu and --slices");
    if (a.grid && *a.grid < 2) return error("--grid must be at least 2");
    const bool split_asked = (!a.gpu_split.empty() && a.gpu_split != "share") || (!a.gpu_share.empty() && a.gpu_share != "0");
    if (a.favor.empty()) a.favor = split_asked ? "speed" : kFavorDefault;
    if (a.favor == "accuracy") {
        if (split_asked) return error("--favor accuracy runs every partition on the CPU: leave out --gpu-split and --gpu-share");
        a.gpu_split = "share";
        a.gpu_share = "0";
    } else {
        if (a.gpu_split.empty()) a.gpu_split = kExactGpuSplit;
        if (a.gpu_share.empty()) a.gpu_share = kExactGpuShare;
    }
    return true;
}

int stack_main(Args& a) {
    const bool exact = a.method == "exact";
    const int64_t cap = streams_cap();
    // ---- the inputs
    std::string combined, ics, snapdir, near;
    if (!a.combined.empty()) {
        combined = py_path(expanduser(a.combined));
        if (!is_file(combined)) die("snapshot not found: " + combined);
        snapdir = path_parent(combined);
        near = snapdir;
    } else {
        std::string sim;
        try {
            sim = require_sim(a.sim);
        } catch (const std::exception& e) {
            die(e.what());
        }
        if (!a.snap) die("--snap is required with --sim / LAMINA_SIM");
        try {
            snapdir = py_path(snapdir_path(sim, *a.snap));
            near = snapdir;               // (Explore's default folder too: one cache serves both)
        } catch (const std::exception& e) {
            die(e.what());
        }
        char name[64];
        std::snprintf(name, sizeof name, "combined_%03d.hdf5", *a.snap);
        combined = path_join(snapdir, name);
        if (!is_file(combined)) die("snapshot not found: " + combined);
    }
    const std::string sim_root = path_parent(snapdir);
    if (a.ics == "none") {
        ics = "";
    } else if (!a.ics.empty()) {
        ics = py_path(expanduser(a.ics));
        if (!is_file(ics)) die("initial positions not found: " + ics);
    } else {
        ics = is_file(path_join(sim_root, kIcsName)) ? path_join(sim_root, kIcsName) : "";
    }
    const Header head = read_header(combined, a.mpc_unit);
    const Geometry geo = geometry(a, head.box);
    std::vector<std::string> fields;
    for (const auto& n : a.fields)
        if (std::find(fields.begin(), fields.end(), n) == fields.end()) fields.push_back(n);
    const int64_t ns = geo.slices, nv = geo.nv, nu = geo.nu;
    const bool sub = !a.range.empty() || !a.window.empty();
    const std::string kind = exact ? "exact_stack" : "pointeval_stack";
    const std::string out = py_path(expanduser(!a.out.empty() ? a.out
                                                              : path_join(snapdir, kind + "_" + a.axis + std::to_string(nu) + "x" +
                                                                                       std::to_string(ns) + (sub ? "_sub" : ""))));
    const std::string cache = py_path(expanduser(!a.cache.empty() ? a.cache : default_cache(near)));
    const bool vel_grad = std::find(fields.begin(), fields.end(), "velDiv") != fields.end();
    auto has = [&](const char* n) { return std::find(fields.begin(), fields.end(), n) != fields.end(); };
    json::array server_options{"--periodic", "--padding", g(a.padding)};
    if (!a.no_vertex_mass) server_options.push_back("--ps-vertex-mass");
    std::array<int64_t, 3> vgrid{}, voff{};
    int64_t k_run = 0;
    if (exact) {
        std::tie(vgrid, voff) = exact_grid(geo, head.box);
        k_run = std::min(ns, exact_slices_per_run(a, fields, nu, nv));
    }
    const int64_t pts_slice = nv * nu;
    std::vector<std::pair<std::string, int64_t>> disk;
    int64_t total = 0;
    for (const auto& n : fields) {
        disk.push_back({n, stack_field_bytes(n, ns, nv, nu)});
        total += disk.back().second;
    }
    const std::string out_parent = path_parent(out);
    const double free = disk_free_bytes(exists(out_parent) ? out_parent : snapdir);

    std::cout << "Stack: " << ns << " slices of " << nu << " x " << nv << " pixels along " << a.axis << " (" << geo.u_axis
              << geo.v_axis << " slices), " << a.axis << " " << g(geo.w0) << ".." << g(geo.w1) << ", slice spacing "
              << f("%.4g", (geo.w1 - geo.w0) / double(ns)) << ", pixel " << f("%.4g", (geo.u1 - geo.u0) / double(nu))
              << " box units\n";
    std::cout << "Method: " << (exact ? "exact cell averages (the pixel x pixel x slice-spacing cell)" : "point evaluation at pixel centres") << "\n";
    if (exact) std::cout << "Favor:  " << favor_text(a) << "\n";
    std::cout << "Snapshot: " << combined << " (z = " << f("%.3f", head.redshift) << ", " << commas(head.particles)
              << " particles, box " << g(head.box) << ")\n";
    std::cout << "Pixels: " << commas(pts_slice) << " per slice, " << commas(pts_slice * ns) << " in all\n";
    std::string dl;
    for (size_t i = 0; i < disk.size(); i++) dl += (i ? ", " : "") + disk[i].first + " " + gb_text(double(disk[i].second));
    std::cout << "Disk:   " << dl << "  = " << gb_text(double(total)) << " in " << out << " (free there: " << gb_text(free) << ")\n";
    const bool one_sweep = exact && sweep_wanted(a, fields);
    if (one_sweep) {
        // (ps_stack_run.cc: 18 bytes per pixel for each of the planes it holds, 96 where they fit, 32 at least)
        const double plane = 18.0 * double(pts_slice), room = sweep_room();
        const double beside = double(head.particles) * 170.0;
        std::cout << "Runs:   one PS-DTFE run that sweeps the box along " << a.axis << " and writes each slice once, on the virtual "
                  << vgrid[0] << " x " << vgrid[1] << " x " << vgrid[2] << " grid: about " << gb_text(beside)
                  << " for the particles and their tessellations and " << gb_text(plane * 32) << " to " << gb_text(plane * 96)
                  << " for the planes at hand (it may take " << gb_text(room) << " of the memory of " << gb_text(physical_memory_bytes())
                  << "; with too little it makes runs of " << k_run << " slices each on the tessellation cache)\n";
    } else if (exact) {
        const double win = double(k_run * pts_slice * exact_cell_bytes(fields));
        const int64_t per_cell = 2 + has("caustic") + 3 * has("velocity") + 7 * has("dispTrace") + 9 * vel_grad;
        std::cout << "Runs:   " << k_run << " slices per PS-DTFE run (" << (ns + k_run - 1) / k_run
                  << " runs for the whole stack) on the virtual " << vgrid[0] << " x " << vgrid[1] << " x " << vgrid[2]
                  << " grid; a run's window holds about " << gb_text(win) << " beside the partitions' tessellations (memory "
                  << gb_text(physical_memory_bytes()) << "); each run also writes about "
                  << gb_text(double(k_run * pts_slice * 4 * per_cell)) << " of grids into the stack folder, copied in while "
                  << "the next run computes\n";
        const auto split = a.partition ? std::optional<std::array<int, 3>>(std::array<int, 3>{a.partition, a.partition, a.partition})
                                       : cached_split(cache, combined, ics, binary_real_bytes(a.binary));
        std::cout << "Cache:  " << cache << ": "
                  << (split && !a.partition ? "partitions " + std::to_string((*split)[0]) + " x " + std::to_string((*split)[1]) +
                                                  " x " + std::to_string((*split)[2]) + " found"
                      : a.partition ? "partitions " + std::to_string(a.partition) + " per axis (--partition)"
                                    : "no partitions of this snapshot yet: the first run builds them (about " +
                                          gb_text(double(head.particles) * 1.3 * 150) + " once)")
                  << "\n";
    } else {
        const int64_t rows = 0 < a.rows_per_request && a.rows_per_request < nv ? a.rows_per_request : nv;
        const int64_t req_pts = rows * nu;
        const int64_t req_mem = req_pts * (kPointBytes + (vel_grad ? 72 + 72 : 0) + 4 * kRecBytes[vel_grad]);
        std::cout << "Server: one request of " << commas(req_pts) << " points holds about " << gb_text(double(req_mem))
                  << " beside the resident tessellations (about 4 streams per point; at z = 0 halos raise it); tessellation "
                  << "cache in " << cache << " (about " << gb_text(double(head.particles) * 1.3 * 150) << " once)\n";
    }
    std::cout.flush();
    if (a.estimate) {
        std::cout << "Time: start with '--max-slices " << (one_sweep ? std::min<int64_t>(ns, 64) : exact ? std::min(ns, k_run * 2) : 3)
                  << "': the log gives the time per slice and the ETA for the rest." << std::endl;
        return 0;
    }

    // ---- the stack folder: create it, or check that it is this stack
    json::object side;
    side["format"] = kStackFormat;
    side["method"] = a.method;
    side["snapshot"] = combined;
    side["initial_positions"] = ics.empty() ? json::value(nullptr) : json::value(ics);
    side["mpc_unit"] = a.mpc_unit;
    side["box"] = head.box;
    side["redshift"] = head.redshift;
    side["axis"] = geo.axis;
    side["u_axis"] = geo.u_axis;
    side["v_axis"] = geo.v_axis;
    side["u0"] = geo.u0;
    side["u1"] = geo.u1;
    side["v0"] = geo.v0;
    side["v1"] = geo.v1;
    side["w0"] = geo.w0;
    side["w1"] = geo.w1;
    side["nu"] = nu;
    side["nv"] = nv;
    side["slices"] = ns;
    json::array sc;
    for (double c : geo.coords) sc.push_back(c);
    side["slice_coords"] = sc;
    json::array fl;
    for (const auto& n : fields) fl.push_back(json::value(n));
    side["fields"] = fl;
    side["server_options"] = server_options;
    if (exact) {
        side["virtual_grid"] = json::array{vgrid[0], vgrid[1], vgrid[2]};
        side["virtual_offset"] = json::array{voff[0], voff[1], voff[2]};
    }
    const std::string sidecar = path_join(out, "stack.json");
    if (is_file(sidecar)) {
        auto have_v = read_json_file(sidecar);
        if (!have_v || !have_v->is_object()) die(sidecar + " cannot be read (not JSON); move the folder away or give another -o");
        const json::object& have = have_v->as_object();
        static const char* const kIdentity[] = {"format", "method", "snapshot", "initial_positions", "mpc_unit", "axis", "u0",
                                                "u1", "v0", "v1", "w0", "w1", "nu", "nv", "slices", "fields", "server_options"};
        std::vector<std::string> diff;
        for (const char* k : kIdentity) {
            const json::value dflt = std::string(k) == "method" ? json::value("point") : json::value(nullptr);
            const json::value av = have.contains(k) ? have.at(k) : dflt;
            const json::value bv = side.contains(k) ? side.at(k) : dflt;
            bool same;
            if (av.is_double() || bv.is_double()) {
                same = is_number(av) && is_number(bv) &&
                       std::fabs(as_double(av) - as_double(bv)) <= 1e-9 * std::max(1.0, std::fabs(as_double(bv)));
            } else {
                same = py_equal(av, bv);
            }
            if (!same) diff.push_back(std::string(k) + ": the folder has " + py_repr(av) + ", this run asks for " + py_repr(bv));
        }
        if (!diff.empty()) {
            std::cout << "!! " << out << " holds another stack; it is left as it is. Give another -o, or move it away:\n";
            for (const auto& d : diff) std::cout << "   " << d << "\n";
            std::cout.flush();
            return kRefused;
        }
    } else {
        fs::create_directories(out);
        if (free < double(total) + 2e9)
            die("not enough free disk in " + out_parent + ": the stack needs " + gb_text(double(total)) + " (+2 GB), " +
                gb_text(free) + " is free");
        for (const auto& [n, bytes] : disk) {
            const std::string p = path_join(out, stack_field(n)->file);
            const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (fd < 0 || ::ftruncate(fd, off_t(bytes)) != 0)
                die("cannot write " + p + ": " + std::strerror(errno));
            ::close(fd);
        }
        {
            const std::string p = path_join(out, "done.u8");
            const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            const std::vector<char> zeros(size_t(ns), 0);
            if (fd < 0 || ::write(fd, zeros.data(), zeros.size()) != ssize_t(zeros.size())) die("cannot write " + p);
            full_flush(fd);
            ::close(fd);
        }
        side["created"] = now_text();
        side["revision"] = revision();
        json::object info;
        for (const auto& n : fields) {
            const StackField* sf = stack_field(n);
            json::object o;
            o["file"] = sf->file;
            o["dtype"] = sf->dtype;
            o["components"] = sf->comps;
            o["unit"] = sf->unit;
            o["meaning"] = stack_meaning(n, a.method);
            info[n] = o;
        }
        side["field_info"] = info;
        write_text(sidecar, py_json_dumps(side, 2));
    }
    for (const auto& [n, bytes] : disk) {
        const std::string p = path_join(out, stack_field(n)->file);
        if (file_stamp(p).size != bytes)
            die(p + " has the wrong size for this stack; move the folder away or give another -o");
    }
    std::vector<uint8_t> done;
    {
        const std::string p = path_join(out, "done.u8");
        std::ifstream in(p, std::ios::binary);
        if (!in) die("[Errno 2] No such file or directory: '" + p + "'");
        done.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (int64_t(done.size()) != ns)
            die(p + " holds " + std::to_string(done.size()) + " entries for " + std::to_string(ns) +
                " slices; move the folder away or give another -o");
    }
    std::vector<int64_t> todo;
    int64_t n_done = 0;
    for (int64_t k = 0; k < ns; k++) {
        if (!done[size_t(k)]) todo.push_back(k);
        else n_done++;
    }
    Log log(path_join(out, "stack.log"));
    if (todo.empty()) {
        log(out + ": all " + std::to_string(ns) + " slices are written; nothing to do");
        if (!a.no_voids) stack_voids(out, geo, fields, log);
        return 0;
    }
    if (a.max_slices > 0 && int64_t(todo.size()) > a.max_slices) todo.resize(size_t(a.max_slices));

    std::unique_ptr<Child> caffeinate;
#ifdef __APPLE__
    if (!a.no_caffeinate && !which("caffeinate").empty()) {
        try {
            ChildSpec spec;
            spec.argv = {"caffeinate", "-i", "-w", std::to_string(getpid())};
            spec.search_path = true;
            caffeinate = std::make_unique<Child>(spec);
        } catch (...) {
        }
    }
#endif
    fs::create_directories(cache);
    const std::string name = path_name(out);
    if (a.max_slices > 0)
        log("== " + name + ": " + std::to_string(todo.size()) + " of " + std::to_string(ns) + " slices to compute (" +
            std::to_string(ns - n_done - int64_t(todo.size())) + " left after this run)");
    else
        log("== " + name + ": " + std::to_string(todo.size()) + " of " + std::to_string(ns) + " slices to compute");
    int rc;
    try {
        std::optional<int> swept;
        if (exact && sweep_wanted(a, fields)) swept = run_sweep(a, combined, ics, head.particles, geo, fields, out, todo, log, vgrid, voff, cap);
        rc = swept ? *swept
             : exact ? run_exact(a, combined, ics, head, geo, fields, out, cache, todo, log, vgrid, voff, k_run, cap)
                     : run_point(a, combined, ics, head, geo, fields, out, cache, todo, log, cap);
        if (rc == 0 && !a.no_voids) {
            int64_t written = 0;
            std::ifstream in(path_join(out, "done.u8"), std::ios::binary);
            char c;
            while (in.get(c)) written += c ? 1 : 0;
            if (written == ns) stack_voids(out, geo, fields, log);
        }
    } catch (const Interrupted&) {
        log("stopped (Ctrl-C): the finished slices are kept; the same command goes on from the next one");
        rc = 130;
    }
    if (caffeinate && caffeinate->running()) caffeinate->signal(SIGTERM);
    return rc;
}

}  // namespace

int run_stack(int argc, char** argv) {
    Args a;
    int rc = 0;
    if (!parse_args(argc, argv, a, rc)) return rc;
    ignore_sigpipe();
    install_interrupt_flag();
    try {
        return stack_main(a);
    } catch (const Exit& e) {
        std::cout.flush();
        std::cerr << e.what() << std::endl;
        return e.code;
    } catch (const Interrupted&) {
        std::cerr << "stopped (Ctrl-C)" << std::endl;
        return 130;
    } catch (const std::exception& e) {
        std::cout.flush();
        std::cerr << "lamina stack: " << e.what() << std::endl;
        return 1;
    }
}

}  // namespace lamina
