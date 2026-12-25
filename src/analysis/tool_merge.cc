// lamina merge: TNG's per-snapshot chunk files -> one h-free combined_NNN.hdf5 per snapshot, and the other chunked
// products (--groupcats, --trees, --ics) merged so their subfiles can be deleted; --add-fields puts the chunks' other
// per-particle datasets into a combined file that is there already, --verify compares a combined file with its chunks
// bit for bit. lamina ics: one TNG initial-conditions file to h-free units.
//
// Every combined_* file is h-FREE: lengths and the box over h, masses over h, the header marked 'HFreeUnits' = h. A
// merge writes under '<name>.partial' and puts the file under its name only once the totals verify against the
// header and its bytes are on the disk, so a stopped or failed merge never leaves a file that looks complete.
//
// The rules, the files and the words are those of the Python tools this replaced (merge_HDF5.py and
// convert_ic_units.py, removed with the port): positions are fl32(x / h) of the chunks' float64 positions
// (fl32(x / fl32(h)) of float32 ones), a carried field is its raw value times h^power in double stored in its own
// type, group catalogue and tree columns with an h in their unit are divided by h in double. Group catalogue and tree columns are now
// written at their full size in one piece (the Python tool grew them chunk by chunk); their values are the same.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "../posix_compat.h"

#include "cli.h"
#include "h5util.h"
#include "manifest.h"
#include "tools.h"
#include "util.h"
#include "../gb_units.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

const std::string kBar(60, '=');
const std::vector<int> kSnapshotNumbers = {0, 4, 17, 33, 50};
constexpr double kHValue = 0.6774;
constexpr hsize_t kBlock = hsize_t(1) << 22;   // rows a pass over a dataset handles at a time
constexpr hsize_t kIcChunk = 8000000;          // particles per IO chunk of the IC conversion

void say(const std::string& s) { std::cout << s << std::endl; }

// ------------------------------------------------------------------ what a merged snapshot holds
enum class Kind { F32, U64 };
struct BaseSet {
    std::string name;
    std::vector<hsize_t> tail;
    Kind kind;
};
struct GroupInfo {
    std::string group;
    std::vector<BaseSet> sets;
};
const std::vector<GroupInfo>& datasets_info() {
    static const std::vector<GroupInfo> info = {
        {"PartType1", {{"Coordinates", {3}, Kind::F32}, {"ParticleIDs", {}, Kind::U64}, {"Velocities", {3}, Kind::F32}}}};
    return info;
}
hid_t native(Kind k) { return k == Kind::F32 ? H5T_NATIVE_FLOAT : H5T_NATIVE_UINT64; }
bool in_info(const GroupInfo& g, const std::string& name) {
    for (const auto& s : g.sets)
        if (s.name == name) return true;
    return false;
}
bool is_info_group(const std::string& name) {
    for (const auto& g : datasets_info())
        if (g.group == name) return true;
    return false;
}
int type_index(const std::string& group) { return group.back() - '0'; }

// The other per-particle datasets of TNG's -Dark snapshots and the power of h in their raw units: only the fallback,
// a chunk's own 'h_scaling' attribute is read first.
const std::map<std::string, double> kHPower = {{"Potential", 0.0}, {"SubfindDMDensity", 2.0}, {"SubfindDensity", 2.0},
                                               {"SubfindHsml", -1.0}, {"SubfindVelDisp", 0.0}};
const std::vector<std::string> kUnitAttrs = {"a_scaling",        "h_scaling",        "length_scaling",
                                             "mass_scaling",     "velocity_scaling", "to_cgs"};
// Group catalogue / tree columns whose raw units carry an h (divided by h at merge), and the h-less ones.
const std::set<std::string> kHDivide = {
    "GroupCM", "GroupPos", "Group_R_Crit200", "Group_R_Crit500", "Group_R_Mean200", "Group_R_TopHat200", "SubhaloCM",
    "SubhaloPos", "SubhaloHalfmassRad", "SubhaloHalfmassRadType", "SubhaloVmaxRad",
    "GroupMass", "GroupMassType", "Group_M_Crit200", "Group_M_Crit500", "Group_M_Mean200", "Group_M_TopHat200",
    "SubhaloMass", "SubhaloMassInHalfRad", "SubhaloMassInHalfRadType", "SubhaloMassInMaxRad", "SubhaloMassInMaxRadType",
    "SubhaloMassInRad", "SubhaloMassInRadType", "SubhaloMassType", "Mass", "MassHistory",
    "SubhaloSpin"};
const std::set<std::string> kHNone = {
    "GroupFirstSub", "GroupLen", "GroupLenType", "GroupNsubs", "GroupVel", "SubhaloGrNr", "SubhaloIDMostbound",
    "SubhaloLen", "SubhaloLenType", "SubhaloParent", "SubhaloVel", "SubhaloVelDisp", "SubhaloVmax", "SubhaloFlag",
    "DescendantID", "FirstProgenitorID", "FirstSubhaloInFOFGroupID", "LastProgenitorID", "MainLeafProgenitorID",
    "NextProgenitorID", "NextSubhaloInFOFGroupID", "NumParticles", "RootDescendantID", "SnapNum", "SubfindID",
    "SubhaloID", "SubhaloIDRaw", "TreeID"};

// ------------------------------------------------------------------ errors, paths, words
// A chunk file that cannot be read: a download stopped half-way, or a file that is not HDF5.
struct ChunkError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// The combined file or the disk, not a chunk.
struct DiskError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string first_line(const std::string& s) { return s.substr(0, s.find('\n')); }
std::string name_of(const std::string& path) { return fs::path(path).filename().generic_string(); }
std::string join(const std::string& a, const std::string& b) { return py_path(a + "/" + b); }
std::string snap3(int n) {
    char b[16];
    std::snprintf(b, sizeof b, "%03d", n);
    return b;
}
std::string join_list(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); i++) out += (i ? sep : "") + v[i];
    return out;
}
// numpy's str() of an integer array: '[2048]', '[   5 2048]'
std::string np_ints(const std::vector<int64_t>& v) {
    size_t w = 0;
    for (auto x : v) w = std::max(w, std::to_string(x).size());
    std::string out = "[";
    for (size_t i = 0; i < v.size(); i++) {
        const std::string s = std::to_string(v[i]);
        out += (i ? " " : "") + std::string(w - s.size(), ' ') + s;
    }
    return out + "]";
}
std::string os_error(int err, const std::string& a, const std::string& b = "") {
    return "[Errno " + std::to_string(err) + "] " + std::strerror(err) + ": '" + a + "'" + (b.empty() ? "" : " -> '" + b + "'");
}
std::string f2(double v, int digits) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", digits, v);
    return b;
}

// what HDF5 says about a file whose bytes stop early, and the size below which a file that does not open cannot be a
// chunk at all; download_snapshots.sh's prune_incomplete uses the same two rules
bool is_incomplete(const std::string& path, const std::string& why) {
    for (const char* k : {"truncated file", "file signature not found", "bad byte number"})
        if (why.find(k) != std::string::npos) return true;
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    return !ec && size < 4096;
}

ChunkError chunk_error(const std::string& path, const std::string& what) {
    const std::string why = first_line(what), name = name_of(path);
    if (is_incomplete(path, why))
        return ChunkError("Error: couldn't read " + name + " (an incomplete download): " + why +
                          "\n  No combined file was written. Run the download again: it removes an incomplete chunk "
                          "and fetches it anew.");
    return ChunkError("Error: couldn't read " + name + " (it cannot be read): " + why + "\n  No combined file was "
                      "written. Delete " + name + " (or fix its permissions) and run the download again.");
}

// f(), with an HDF5 failure turned into the ChunkError of chunk 'path'
template <class F>
auto in_chunk(const std::string& path, F&& f) -> decltype(f()) {
    try {
        return f();
    } catch (const h5::Error& e) {
        throw chunk_error(path, e.what());
    }
}
// f(), with an HDF5 failure turned into a DiskError
template <class F>
auto on_disk(F&& f) -> decltype(f()) {
    try {
        return f();
    } catch (const h5::Error& e) {
        throw DiskError(e.what());
    }
}

h5::Id open_chunk(const std::string& path) {
    return in_chunk(path, [&] { return h5::open_file(path); });
}

std::string refetch(const std::string& name) {
    return "run scripts/download_snapshots.sh from a shell with " + name + " moved aside (it skips a snapshot whose "
           "combined file is there, and Lamina's Data tab would merge the snapshot anew), then move it back";
}

// ------------------------------------------------------------------ the partial file and putting it in place
char g_partial[4096] = {0};   // removed when a signal stops the tool
void signal_exit(int sig) {
    if (g_partial[0]) unlink(g_partial);
    _exit(128 + sig);
}
void set_partial(const std::string& p) {
    std::snprintf(g_partial, sizeof g_partial, "%s", p.c_str());
}
void unlink_partial(const std::string& p) {
    std::error_code ec;
    fs::remove(p, ec);
    if (p == g_partial) g_partial[0] = 0;
}
// The name a merge writes under until its totals verify; a stale one (a merge stopped half-way) goes first.
std::string partial_of(const std::string& output) {
    const std::string partial = output + ".partial";
    unlink_partial(partial);
    set_partial(partial);
    return partial;
}

// A file's (or a folder's) bytes on the disk itself: macOS' full flush where there is one, else fsync. '' or the error.
std::string flush_path(const std::string& path) {
#ifdef _WIN32
    if (std::filesystem::is_directory(path)) return "";     // (Windows flushes no folder; the rename is the runtime's)
    const int fd = open(path.c_str(), O_RDWR | O_BINARY);   // (_commit: FlushFileBuffers needs write access)
#else
    const int fd = open(path.c_str(), O_RDONLY);
#endif
    if (fd < 0) return os_error(errno, path);
    int rc = -1;
#ifdef F_FULLFSYNC
    rc = fcntl(fd, F_FULLFSYNC);
#endif
    if (rc != 0) rc = fsync(fd);
    const int err = errno;
    close(fd);
    return rc == 0 ? "" : os_error(err, path);
}

// The finished .partial under its final name, its bytes on the disk first; false (the .partial removed, what was under
// the name before as it was) when the disk refuses.
bool put(const std::string& partial, const std::string& output) {
    std::string err = flush_path(partial);
    if (err.empty() && lamina_rename(partial.c_str(), output.c_str()) != 0) err = os_error(errno, partial, output);
    if (!err.empty()) {
        unlink_partial(partial);
        say("\nError: could not put " + name_of(output) + " in place: " + err + "\n  Nothing was changed.");
        return false;
    }
    g_partial[0] = 0;
    return true;
}

void delete_chunks(const std::vector<std::string>& files, bool verified, const std::string& what) {
    if (!verified) {
        say("  NOT deleting " + what + " chunks: the merged totals did not verify.");
        return;
    }
    std::set<std::string> folders;   // the combined file's name on the disk before its sources go
    for (const auto& f : files) folders.insert(fs::path(f).parent_path().generic_string());
    for (const auto& d : folders) flush_path(d.empty() ? "." : d);
    for (const auto& f : files)
        if (unlink(f.c_str()) != 0) throw DiskError(os_error(errno, f));
    say("  Deleted " + std::to_string(files.size()) + " " + what + " chunk file(s).");
}

// ------------------------------------------------------------------ chunk files
// Chunk files sorted by their trailing index (the concatenation order); a name whose index is not a number is no chunk.
std::vector<std::string> sorted_chunks(const std::string& dir, const std::string& prefix, std::vector<long long>* numbers = nullptr) {
    std::vector<std::pair<long long, std::string>> found;
    std::error_code ec;
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir, ec)) names.push_back(e.path().filename().generic_string());
    std::sort(names.begin(), names.end());
    for (const auto& nm : names) {
        if (!starts_with(nm, prefix) || !ends_with(nm, ".hdf5") || nm.size() < prefix.size() + 5) continue;
        const std::string stem = nm.substr(0, nm.size() - 5);
        const std::string idx = stem.substr(stem.rfind('.') + 1);
        if (idx.empty() || !std::all_of(idx.begin(), idx.end(), [](char c) { return c >= '0' && c <= '9'; })) continue;
        try {
            found.emplace_back(std::stoll(idx), join(dir, nm));
        } catch (const std::exception&) {
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::string> out;
    for (auto& f : found) out.push_back(f.second);
    if (numbers)
        for (auto& f : found) numbers->push_back(f.first);
    return out;
}

// The chunk count the header of the first chunk found promises, or none.
std::optional<int64_t> expected_chunks(const std::vector<std::string>& found, const std::string& attr) {
    if (found.empty()) return std::nullopt;
    h5::Id f = open_chunk(found[0]);
    return in_chunk(found[0], [&]() -> std::optional<int64_t> {
        if (!h5::is_group(f, "Header")) return std::nullopt;
        h5::Id hd = h5::open_group(f, "Header");
        if (!h5::has_attr(hd, attr)) return std::nullopt;
        const auto v = h5::attr_ints(hd, attr);
        if (v.empty()) throw h5::Error("an empty " + attr);
        return v[0];
    });
}

void report_missing(const std::vector<std::string>& input, std::optional<int64_t> n_header,
                    const std::string& merged = "") {
    std::vector<std::string> missing;
    for (const auto& f : input)
        if (!fs::exists(f)) missing.push_back(f);
    say("\nProblem: Can't find " + (missing.empty() ? std::string("any") : std::to_string(missing.size())) +
        " subfile(s)" + (n_header && *n_header ? " (the header promises " + std::to_string(*n_header) + ")" : "") + ":");
    for (const auto& f : missing) say("  Missing: " + f);
    if (!merged.empty())
        say("  Nothing was changed. To fetch what is missing, " + refetch(merged) + "; or check -d / -n.\n");
    else
        say("  No combined file was written. Run the download again (it fetches what is missing), or check -d / -n.\n");
}

struct Chunks {
    std::vector<std::string> input, found;
    std::optional<int64_t> n_header;
};
// The chunk files a snapshot's header promises (-n when given), the ones on disk, and the header's count.
Chunks snapshot_chunks(const std::string& s, const std::string& dir, int num_subfiles) {
    Chunks c;
    c.found = sorted_chunks(dir, "snap_" + s + ".");
    c.n_header = expected_chunks(c.found, "NumFilesPerSnapshot");
    if (num_subfiles && c.n_header && *c.n_header != num_subfiles)
        say("  WARNING: -n " + std::to_string(num_subfiles) + " given, but the header says " +
            std::to_string(*c.n_header) + " chunk(s) per snapshot");
    const int64_t n = num_subfiles ? num_subfiles : (c.n_header && *c.n_header ? *c.n_header : int64_t(c.found.size()));
    for (int64_t i = 0; i < n; i++) c.input.push_back(join(dir, "snap_" + s + "." + std::to_string(i) + ".hdf5"));
    return c;
}

// ------------------------------------------------------------------ values as a merge writes them
// The power of h in a chunk dataset's raw units: its 'h_scaling' attribute, else the table; none when neither says.
std::optional<double> h_power(const std::string& name, hid_t dset) {
    if (h5::has_attr(dset, "h_scaling")) {
        const auto v = h5::attr_doubles(dset, "h_scaling");
        if (v.empty()) throw h5::Error("an empty h_scaling");
        return v[0];
    }
    auto it = kHPower.find(name);
    if (it == kHPower.end()) return std::nullopt;
    return it->second;
}

struct Extra {
    std::vector<hsize_t> tail;
    h5::Id type;                     // the chunks' file type
    std::optional<double> power;
    std::string src_file;            // the first chunk that has it: its unit attributes
};
using Extras = std::map<std::string, Extra>;   // name order

// The per-particle datasets a group of the chunks holds beside the merged ones: the union over the chunks.
Extras extra_fields(const std::vector<std::string>& input, const GroupInfo& gi) {
    Extras fields;
    for (const auto& fname : input) {
        h5::Id f = open_chunk(fname);
        in_chunk(fname, [&] {
            if (!h5::is_group(f, gi.group)) return;
            h5::Id src = h5::open_group(f, gi.group);
            for (const auto& name : h5::members(src)) {
                if (!h5::is_dataset(src, name) || in_info(gi, name)) continue;
                h5::Id d = h5::open_dataset(src, name);
                const auto shape = h5::shape_of(d);
                if (shape.scalar()) continue;
                h5::Id t = h5::type_of(d);
                auto it = fields.find(name);
                if (it != fields.end()) {
                    if (shape.tail() != it->second.tail || !h5::same_type(t, it->second.type))
                        throw ChunkError("Error: " + gi.group + "/" + name + " has another shape or type in " +
                                         name_of(fname) + " than in an earlier chunk.\n  No combined file was written.");
                    continue;
                }
                Extra e;
                e.tail = shape.tail();
                e.power = h_power(name, d);
                if (e.power && *e.power != 0.0 && !h5::is_float(t)) e.power.reset();
                e.type = std::move(t);
                e.src_file = fname;
                fields.emplace(name, std::move(e));
            }
        });
    }
    return fields;
}

// A dataset for a carried field at its full size, with TNG's unit attributes ('h_scaling' 0 once the h is out).
h5::Id create_extra(hid_t group, const std::string& gname, const std::string& name, hsize_t rows, const Extra& e) {
    std::vector<hsize_t> dims = {rows};
    dims.insert(dims.end(), e.tail.begin(), e.tail.end());
    h5::Id d = on_disk([&] { return h5::create_dataset(group, name, e.type, dims); });
    h5::Id f = open_chunk(e.src_file);
    in_chunk(e.src_file, [&] {
        h5::Id src = h5::open_dataset(f, gname + "/" + name);
        for (const auto& k : kUnitAttrs)
            if (h5::has_attr(src, k)) {
                if (k == "h_scaling" && e.power) on_disk([&] { h5::set_attr_f64(d, k, 0.0); });
                else on_disk([&] { h5::copy_attr(src, k, d); });
            }
    });
    if (!e.power)
        say("  WARNING: /" + gname + "/" + name + " cannot be made h-free (no 'h_scaling' attribute and not a known "
            "field, or whole numbers with an h in their unit) -- copied RAW; classify it in src/analysis/tool_merge.cc "
            "(kHPower) before trusting its values");
    else
        on_disk([&] { h5::set_attr_f64(d, "h_power_applied", *e.power); });
    return d;
}

enum class Op { AsIs, Coord, Power };

// Rows lo .. lo+n of chunk dataset 'src' as a merge writes them (Coordinates over h, a carried field times h^power,
// the rest as it is), in the type 'out' (a native type): numpy's arithmetic in the data's own type, then astype(out).
void merged_values(hid_t src, hsize_t lo, hsize_t n, Op op, double h, std::optional<double> power, hid_t out,
                   std::vector<unsigned char>& buf) {
    const auto shape = h5::shape_of(src);
    const size_t elems = size_t(n * (shape.scalar() ? 1 : shape.row_elems()));
    h5::Id st = h5::type_of(src);
    const bool src_f = h5::is_float(st), out_f = h5::is_float(out);
    const size_t osz = h5::type_size(out);
    buf.assign(std::max<size_t>(1, elems) * osz, 0);
    if (op == Op::Power && (!power || *power == 0.0)) op = Op::AsIs;
    if (op == Op::AsIs && !(src_f && out_f)) {
        h5::read_rows(src, lo, n, out, buf.data());
        return;
    }
    std::vector<double> v(elems);
    const double hp = op == Op::Power ? std::pow(h, *power) : 1.0;
    if (src_f && h5::type_size(st) == 4) {
        std::vector<float> f(elems);
        h5::read_rows(src, lo, n, H5T_NATIVE_FLOAT, f.data());
        const float h32 = float(h);
        for (size_t i = 0; i < elems; i++) {
            float x = f[i];
            if (op == Op::Coord) x = x / h32;
            else if (op == Op::Power) x = float(double(x) * hp);
            v[i] = double(x);
        }
    } else {
        h5::read_rows(src, lo, n, H5T_NATIVE_DOUBLE, v.data());
        for (size_t i = 0; i < elems; i++) {
            if (op == Op::Coord) v[i] = v[i] / h;
            else if (op == Op::Power) v[i] = v[i] * hp;
        }
    }
    if (out_f && osz == 4) {
        auto* o = reinterpret_cast<float*>(buf.data());
        for (size_t i = 0; i < elems; i++) o[i] = float(v[i]);
    } else if (out_f && osz == 8) {
        std::memcpy(buf.data(), v.data(), elems * 8);
    } else {   // another type: HDF5's conversion
        std::vector<unsigned char> tmp(std::max(elems * 8, elems * osz));
        std::memcpy(tmp.data(), v.data(), elems * 8);
        if (H5Tconvert(H5T_NATIVE_DOUBLE, out, elems, tmp.data(), nullptr, H5P_DEFAULT) < 0)
            throw h5::Error("Can't convert values: " + h5::error_text());
        std::memcpy(buf.data(), tmp.data(), elems * osz);
    }
}

Op op_of(const std::string& name, const Extras& extras) {
    if (name == "Coordinates") return Op::Coord;
    if (extras.count(name)) return Op::Power;
    return Op::AsIs;
}
std::optional<double> power_of(const std::string& name, const Extras& extras) {
    auto it = extras.find(name);
    return it == extras.end() ? std::nullopt : it->second.power;
}
// numpy's name of an HDF5 numeric type ('int32', 'uint64', 'float32')
std::string np_dtype_name(hid_t type) {
    const size_t bits = h5::type_size(type) * 8;
    if (h5::is_float(type)) return "float" + std::to_string(bits);
    if (h5::is_integer(type)) return std::string(H5Tget_sign(type) == H5T_SGN_NONE ? "uint" : "int") + std::to_string(bits);
    return "another type";
}
h5::Id native_of(hid_t type) {
    const hid_t t = H5Tget_native_type(type, H5T_DIR_ASCEND);
    if (t < 0) throw h5::Error("Unable to get a native type: " + h5::error_text());
    return h5::Id(t);
}

// {group: {dataset: rows}} summed over the chunks, from the shapes alone.
using Rows = std::map<std::string, std::map<std::string, int64_t>>;
Rows chunk_rows(const std::vector<std::string>& input, const std::map<std::string, std::vector<std::string>>& names_of) {
    Rows rows;
    for (const auto& [g, names] : names_of)
        for (const auto& n : names) rows[g][n] = 0;
    for (const auto& fname : input) {
        h5::Id f = open_chunk(fname);
        in_chunk(fname, [&] {
            for (auto& [g, names] : rows) {
                if (!h5::exists(f, g)) continue;
                h5::Id grp = h5::open_group(f, g);
                for (auto& [n, r] : names)
                    if (h5::exists(grp, n)) {
                        h5::Id d = h5::open_dataset(grp, n);
                        r += int64_t(h5::shape_of(d).rows());
                    }
            }
        });
    }
    return rows;
}

// a type whose particles the header counts and a merged snapshot does not carry
std::string not_carried(int64_t n, size_t type) {
    return "the chunks hold " + std::to_string(n) + " particles of PartType" + std::to_string(type) +
           ", which a merged snapshot does not carry";
}

const std::string kDropAnyway = "--verify --delete-chunks --drop-other-types deletes them with these particles.";

hsize_t chunk_particles(hid_t f, const std::string& g) {
    h5::Id d = h5::open_dataset(f, g + "/ParticleIDs");
    return h5::shape_of(d).rows();
}

// ------------------------------------------------------------------ merging a snapshot
struct WriteResult {
    std::vector<int64_t> total = std::vector<int64_t>(6, 0), expected = std::vector<int64_t>(6, 0);
    std::set<int> types;
    std::vector<std::string> short_sets;
};

WriteResult write_snapshot(const std::string& output, const std::vector<std::string>& input, double h, double box_phys) {
    WriteResult res;
    h5::Id fo = on_disk([&] { return h5::create_file(output); });
    {
        h5::Id first = open_chunk(input[0]);
        in_chunk(input[0], [&] {
            for (const char* g : {"Config", "Parameters", "Header"})
                if (h5::exists(first, g)) on_disk([&] { h5::copy_object(first, g, fo, g); });
        });
    }
    h5::Id header = on_disk([&] { return h5::open_group(fo, "Header"); });
    std::vector<int64_t> nt;
    on_disk([&] {
        h5::set_attr_f64(header, "BoxSize", box_phys);
        // MassTable is 1e10 Msun/h in the raw chunks: converted like everything else, the file marked
        auto mt = h5::attr_doubles(header, "MassTable");
        const auto dims = h5::attr_dims(header, "MassTable");
        for (auto& m : mt) m /= h;
        h5::set_attr_f64(header, "MassTable", mt, dims);
        h5::set_attr_f64(header, "HFreeUnits", h);
    });

    std::map<std::string, Extras> extras;
    std::map<std::string, std::vector<std::string>> names_of;
    for (const auto& gi : datasets_info()) {
        extras[gi.group] = extra_fields(input, gi);
        for (const auto& s : gi.sets) names_of[gi.group].push_back(s.name);
        for (const auto& [n, e] : extras[gi.group]) names_of[gi.group].push_back(n);
    }
    const Rows rows = chunk_rows(input, names_of);
    for (const auto& gi : datasets_info()) res.total[size_t(type_index(gi.group))] = rows.at(gi.group).at("ParticleIDs");

    // the header's totals; TNG splits them into a low and a high 32-bit word
    on_disk([&] {
        const auto low = h5::attr_ints(header, "NumPart_Total");
        for (size_t t = 0; t < 6 && t < low.size(); t++) res.expected[t] = low[t];
        if (h5::has_attr(header, "NumPart_Total_HighWord")) {
            const auto high = h5::attr_ints(header, "NumPart_Total_HighWord");
            for (size_t t = 0; t < 6 && t < high.size(); t++) res.expected[t] += high[t] << 32;
            h5::set_attr_u32(header, "NumPart_Total_HighWord", std::vector<uint32_t>(6, 0), {6});
        }
        h5::set_attr_i64(header, "NumPart_ThisFile", res.total, {6});
        h5::set_attr_i64(header, "NumPart_Total", res.total, {6});
    });
    for (const auto& gi : datasets_info()) res.types.insert(type_index(gi.group));
    for (const auto& [g, names] : rows)
        for (const auto& [n, r] : names)
            if (r != res.total[size_t(type_index(g))]) res.short_sets.push_back(g + "/" + n);
    bool mismatch = false;
    for (int t : res.types) mismatch |= res.expected[size_t(t)] != res.total[size_t(t)];
    if (!res.short_sets.empty() || mismatch) {
        if (!header.close() || !fo.close()) throw DiskError("Unable to close the file: " + h5::error_text());
        return res;
    }

    struct Out {
        h5::Id dset, native;
        hsize_t filled = 0, rows = 0;
    };
    std::map<std::string, std::map<std::string, Out>> outs;
    std::vector<h5::Id> groups;
    for (const auto& gi : datasets_info()) {
        h5::Id group = on_disk([&] { return h5::create_group(fo, gi.group); });
        const hsize_t n = hsize_t(res.total[size_t(type_index(gi.group))]);
        for (const auto& s : gi.sets) {
            std::vector<hsize_t> dims = {n};
            dims.insert(dims.end(), s.tail.begin(), s.tail.end());
            Out o;
            o.dset = on_disk([&] { return h5::create_dataset(group, s.name, native(s.kind), dims); });
            o.native = native_of(native(s.kind));
            o.rows = n;
            outs[gi.group][s.name] = std::move(o);
        }
        std::vector<std::string> carried;
        for (const auto& [name, e] : extras[gi.group]) {
            Out o;
            o.dset = create_extra(group, gi.group, name, n, e);
            o.native = native_of(e.type);
            o.rows = n;
            outs[gi.group][name] = std::move(o);
            carried.push_back(name);
        }
        if (!carried.empty()) say("  " + gi.group + ": also carrying " + join_list(carried, ", "));
        groups.push_back(std::move(group));
    }

    std::vector<unsigned char> buf;
    for (size_t idx = 0; idx < input.size(); idx++) {
        const std::string& fname = input[idx];
        say("  [" + std::to_string(idx + 1) + "/" + std::to_string(input.size()) + "] Reading " + name_of(fname) + "...");
        h5::Id fi = open_chunk(fname);
        for (const auto& gi : datasets_info()) {
            // the merged datasets first, then the carried ones (name order), as the Python tool
            std::vector<std::string> order;
            for (const auto& s : gi.sets) order.push_back(s.name);
            for (const auto& [n, e] : extras[gi.group]) order.push_back(n);
            for (const auto& name : order) {
                Out& o = outs[gi.group][name];
                hsize_t data_rows = 0, n = 0;
                const bool have = in_chunk(fname, [&] {
                    if (!(h5::exists(fi, gi.group) && h5::exists(fi, gi.group + "/" + name))) return false;
                    h5::Id d = h5::open_dataset(fi, gi.group + "/" + name);
                    data_rows = h5::shape_of(d).rows();
                    n = chunk_particles(fi, gi.group);
                    return true;
                });
                if (!have) continue;   // a chunk without particles of this type
                if (data_rows != n)
                    throw ChunkError("Error: " + name_of(fname) + " holds " + std::to_string(data_rows) + " rows of " +
                                     gi.group + "/" + name + ", its particles " + std::to_string(n) +
                                     ".\n  No combined file was written.");
                if (o.filled + data_rows > o.rows)
                    throw ChunkError("Error: " + name_of(fname) + " holds more rows of " + gi.group + "/" + name +
                                     " than when the merge began.\n  No combined file was written.");
                h5::Id d = in_chunk(fname, [&] { return h5::open_dataset(fi, gi.group + "/" + name); });
                for (hsize_t i = 0; i < data_rows; i += kBlock) {
                    const hsize_t m = std::min(kBlock, data_rows - i);
                    in_chunk(fname, [&] {
                        merged_values(d, i, m, op_of(name, extras[gi.group]), h, power_of(name, extras[gi.group]),
                                      o.native, buf);
                    });
                    on_disk([&] { h5::write_rows(o.dset, o.filled + i, m, o.native, buf.data()); });
                }
                o.filled += data_rows;
            }
        }
    }
    std::vector<std::string> unfilled;
    for (const auto& gi : datasets_info())
        for (auto& [name, o] : outs[gi.group])
            if (o.filled != o.rows) unfilled.push_back(gi.group + "/" + name);
    if (!unfilled.empty())
        throw ChunkError("Error: the chunks hold fewer rows of " + join_list(unfilled, ", ") +
                         " than when the merge began.\n  No combined file was written.");
    for (auto& [g, m] : outs)
        for (auto& [n, o] : m)
            if (!o.dset.close()) throw DiskError("Unable to close a dataset: " + h5::error_text());
    for (auto& g : groups) g.close();
    header.close();
    if (!fo.close()) throw DiskError("Unable to close the file: " + h5::error_text());
    return res;
}

bool merge_snapshot_body(const std::string& s, const std::string& dir, const std::string& output, int num_subfiles,
                         double h, bool del, bool drop_types, bool& kept) {
    const std::string partial = partial_of(output);
    const Chunks c = snapshot_chunks(s, dir, num_subfiles);
    if (c.found.empty() && fs::exists(output)) {
        say("  " + name_of(output) + " already exists and no chunks are left: nothing to merge");
        return true;
    }
    say("Merging " + std::to_string(c.input.size()) + " subfiles...");
    bool missing = c.input.empty();
    for (const auto& f : c.input) missing |= !fs::exists(f);
    if (missing) {
        report_missing(c.input, c.n_header);
        return false;
    }
    double box = 0;
    {
        h5::Id f = open_chunk(c.input[0]);
        box = in_chunk(c.input[0], [&] {
            h5::Id hd = h5::open_group(f, "Header");
            return h5::attr_doubles(hd, "BoxSize").at(0);
        });
    }
    const double box_phys = box / h;
    WriteResult r;
    try {
        r = write_snapshot(partial, c.input, h, box_phys);
    } catch (const ChunkError&) {
        unlink_partial(partial);
        throw;
    } catch (const DiskError& e) {
        unlink_partial(partial);
        say("\nError: could not write " + partial + ": " + std::string(e.what()) + "\n  No combined file was written.");
        return false;
    }
    bool verified = true;
    for (int t : r.types) verified &= r.expected[size_t(t)] == r.total[size_t(t)];
    std::vector<int64_t> merged, exp;
    for (auto v : r.total)
        if (v > 0) merged.push_back(v);
    for (int t : r.types) exp.push_back(r.expected[size_t(t)]);
    say("\n  Particles merged: " + np_ints(merged) + (verified ? "" : "  (MISMATCH vs header total " + np_ints(exp) + ")"));
    if (!verified) {
        unlink_partial(partial);
        say("  No combined file was written: the chunks do not hold what the header promises. Run the download "
            "again, then the merge.");
        return false;
    }
    if (!r.short_sets.empty()) {
        unlink_partial(partial);
        say("  No combined file was written: not every particle has a value of " + join_list(r.short_sets, ", ") +
            " (a chunk without that dataset). Run the download again, then the merge.");
        return false;
    }
    if (!put(partial, output)) return false;
    say("Saved to: " + output);
    say("  Physical box size: " + f2(box_phys, 2) + " kpc");
    if (!del) return true;
    bool others = false;
    for (size_t t = 0; t < r.expected.size(); t++)
        if (r.expected[t] && !r.types.count(int(t))) {
            say("  " + not_carried(r.expected[t], t));
            others = true;
        }
    kept = others && !drop_types;
    if (kept) say("  NOT deleting the chunks of snapshot " + s + ": " + kDropAnyway);
    else delete_chunks(c.input, verified, "snapshot");
    return true;
}

// kept: merged, but its chunks stay (they hold particles that the merged file does not)
bool merge_snapshot(int snap, int num_subfiles, const std::string& base, double h, bool del, bool drop_types, bool& kept) {
    const std::string s = snap3(snap), dir = join(base, "snapdir_" + s), output = join(dir, "combined_" + s + ".hdf5");
    say("\n" + kBar);
    say("Processing snapshot " + s);
    say("Directory: " + dir);
    bool ok = false;
    try {
        ok = merge_snapshot_body(s, dir, output, num_subfiles, h, del, drop_types, kept);
    } catch (const ChunkError& e) {
        say("\n" + std::string(e.what()));
        ok = false;
    }
    say(kBar);
    return ok;
}

// ------------------------------------------------------------------ --add-fields
void chunk_problem(const ChunkError& e, const std::string& merged) {
    say("\n" + first_line(e.what()) + "\n  Nothing was changed. To fetch a damaged chunk anew, delete it and " +
        refetch(merged) + ".");
}

// Every dataset under a group, recursively ('PartType1/Coordinates'), as h5py's visititems finds them.
void dataset_paths(hid_t loc, const std::string& prefix, std::vector<std::string>& out) {
    h5::Id g = h5::open_group(loc, prefix.empty() ? "/" : prefix);
    for (const auto& n : h5::members(g)) {
        const std::string p = prefix.empty() ? n : prefix + "/" + n;
        if (h5::is_dataset(loc, p)) out.push_back(p);
        else if (h5::is_group(loc, p)) dataset_paths(loc, p, out);
    }
}

// Whether every dataset of a is in b with the same shape, type and values (bit for bit); the first that is not, or ''.
std::string same_datasets(hid_t fa, hid_t fb) {
    std::vector<std::string> names;
    dataset_paths(fa, "", names);
    std::vector<unsigned char> ba, bb;
    for (const auto& name : names) {
        if (!h5::is_dataset(fb, name)) return name;
        h5::Id a = h5::open_dataset(fa, name), b = h5::open_dataset(fb, name);
        const auto sa = h5::shape_of(a), sb = h5::shape_of(b);
        h5::Id ta = h5::type_of(a), tb = h5::type_of(b);
        if (sa.dims != sb.dims || !h5::same_type(ta, tb)) return name;
        const size_t row = size_t(h5::type_size(ta) * (sa.scalar() ? 1 : sa.row_elems()));
        const hsize_t rows = sa.scalar() ? 1 : sa.rows();
        for (hsize_t i = 0; i < rows; i += kBlock) {
            const hsize_t m = std::min(kBlock, rows - i);
            ba.assign(std::max<size_t>(1, size_t(m) * row), 0);
            bb.assign(ba.size(), 0);
            h5::read_rows(a, i, m, ta, ba.data());
            h5::read_rows(b, i, m, tb, bb.data());
            if (ba != bb) return name;
        }
    }
    return "";
}

// Dataset 'name' of src into dst_group in one piece, its type, values and attributes as they are.
void copy_laid_out(hid_t src_group, const std::string& name, hid_t dst_group) {
    h5::Id s = h5::open_dataset(src_group, name);
    const auto shape = h5::shape_of(s);
    h5::Id t = h5::type_of(s);
    h5::Id d = h5::create_dataset(dst_group, name, t, shape.dims);
    h5::copy_attrs(s, d);
    const size_t row = size_t(h5::type_size(t) * (shape.scalar() ? 1 : shape.row_elems()));
    const hsize_t rows = shape.scalar() ? 1 : shape.rows();
    std::vector<unsigned char> buf;
    for (hsize_t i = 0; i < rows; i += kBlock) {
        const hsize_t m = std::min(kBlock, rows - i);
        buf.assign(std::max<size_t>(1, size_t(m) * row), 0);
        h5::read_rows(s, i, m, t, buf.data());
        h5::write_rows(d, i, m, t, buf.data());
    }
    if (!d.close()) throw h5::Error("Unable to close dataset " + name + ": " + h5::error_text());
}

// The run records beside a merged file that grew ('was': its stamp before) with its size now: the particles that their
// runs read are the same. The outputs whose record could not be written.
std::vector<std::string> grown_input(const std::string& dir, const std::string& file, const FileStamp& was) {
    std::vector<std::string> failed, records;
    const std::string sfx = ".manifest.json";
    const FileStamp now = file_stamp(file);
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec))
        if (const std::string n = e.path().generic_string(); ends_with(n, sfx)) records.push_back(n.substr(0, n.size() - sfx.size()));
    for (const auto& root : records) {
        auto grown = [&](json::object& m) {
            bool any = false;
            json::value* run = m.if_contains("run");
            json::value* in = run && run->is_object() ? run->as_object().if_contains("inputs") : nullptr;
            if (!in || !in->is_object()) return false;
            for (auto& kv : in->as_object()) {
                json::object* o = kv.value().if_object();
                if (!o || !o->contains("size") || !o->contains("mtime_ns") || json_int(o->at("size")) != was.size ||
                    json_int(o->at("mtime_ns")) != was.mtime_ns || name_of(std::string(kv.key())) != name_of(file))
                    continue;
                (*o)["size"] = now.size;
                (*o)["mtime_ns"] = now.mtime_ns;
                any = true;
            }
            return any;
        };
        try {
            json::object m = read_manifest(root).value_or(json::object{});
            if (grown(m)) update_manifest(root, [&](json::object& o) { grown(o); });
        } catch (const std::exception&) {
            failed.push_back(name_of(root));
        }
    }
    std::sort(failed.begin(), failed.end());
    return failed;
}

// add_fields' answer: true (the file carries them all), false, or none (no chunk left and nothing to add from)
std::optional<bool> add_fields_body(const std::string& s, const std::string& dir, const std::string& output,
                                    const std::string& partial, int num_subfiles) {
    if (!fs::exists(output)) {
        say("  Problem: there is no " + name_of(output) + " to add to. Merge the snapshot first (without --add-fields).");
        return false;
    }
    const Chunks c = snapshot_chunks(s, dir, num_subfiles);
    struct stat stamp {};
    if (stat(output.c_str(), &stamp) != 0) throw DiskError(os_error(errno, output));
    h5::Id fold = on_disk([&] { return h5::open_file(output); });
    if (c.found.empty()) {
        std::vector<std::string> have;
        on_disk([&] {
            for (const auto& gi : datasets_info()) {
                if (!h5::exists(fold, gi.group)) continue;
                h5::Id g = h5::open_group(fold, gi.group);
                for (const auto& n : h5::members(g))
                    if (!in_info(gi, n)) have.push_back(gi.group + "/" + n);
            }
        });
        if (!have.empty()) {
            std::vector<std::string> names;
            for (const auto& p : have) names.push_back(p.substr(p.find('/') + 1));
            say("  " + name_of(output) + " carries " + join_list(names, ", ") + " and no chunks are left: nothing to add");
            return true;
        }
        say("  No chunk of snapshot " + s + " is left, and " + name_of(output) + " carries nothing beside positions, "
            "velocities and IDs: nothing to add from.\n  If its chunks held other fields (TNG's full snapshots do), " +
            refetch(name_of(output)) + "; then --add-fields.");
        return std::nullopt;
    }
    bool missing = false;
    for (const auto& f : c.input) missing |= !fs::exists(f);
    if (missing) {
        report_missing(c.input, c.n_header, name_of(output));
        return false;
    }
    const double h = on_disk([&] {
        h5::Id hd = h5::open_group(fold, "Header");
        return h5::has_attr(hd, "HFreeUnits") ? h5::attr_doubles(hd, "HFreeUnits").at(0) : 0.0;
    });
    if (h == 0.0) {
        say("  Problem: " + name_of(output) + " has no 'HFreeUnits' marker (a merge from before the unit conversion). "
            "Merge the snapshot anew instead.");
        return false;
    }
    std::map<std::string, Extras> todo;
    bool any = false;
    for (const auto& gi : datasets_info()) {
        Extras fields = extra_fields(c.input, gi);
        const bool has_g = on_disk([&] { return h5::exists(fold, gi.group); });
        for (auto& [n, e] : fields)
            if (!has_g || !on_disk([&] { return h5::exists(fold, gi.group + "/" + n); })) {
                todo[gi.group].emplace(n, std::move(e));
                any = true;
            }
    }
    if (!any) {
        say("  " + name_of(output) + " already carries every per-particle dataset of its chunks: nothing to add");
        return true;
    }
    std::vector<std::string> adding;
    for (const auto& [g, v] : todo)
        for (const auto& [n, e] : v) adding.push_back(g + "/" + n);
    say("  Adding " + join_list(adding, ", "));
    // before anything is written: one row a particle in every dataset to add, room for the copy, and the chunks'
    // particles the file's own, ID for ID in order
    std::map<std::string, std::vector<std::string>> names_of;
    for (const auto& [g, v] : todo) {
        if (v.empty()) continue;
        names_of[g].push_back("ParticleIDs");
        for (const auto& [n, e] : v) names_of[g].push_back(n);
    }
    const Rows rows = chunk_rows(c.input, names_of);
    std::map<std::string, int64_t> count;
    for (const auto& [g, names] : rows)
        count[g] = on_disk([&]() -> int64_t {
            return h5::exists(fold, g) ? int64_t(chunk_particles(fold, g)) : -1;
        });
    std::vector<std::string> short_sets;
    for (const auto& [g, names] : rows)
        for (const auto& [n, r] : names)
            if (r != count[g]) short_sets.push_back(g + "/" + n);
    std::sort(short_sets.begin(), short_sets.end());
    if (!short_sets.empty()) {
        say("\n  Problem: not every particle has a value of " + join_list(short_sets, ", ") + " (the chunks hold another "
            "number of particles than the file, or one lacks the dataset). Nothing was changed.");
        return false;
    }
    double need = double(stamp.st_size);
    for (const auto& [g, names] : rows)
        for (const auto& [n, e] : todo[g]) {
            double per = double(h5::type_size(e.type));
            for (auto t : e.tail) per *= double(t);
            need += double(count[g]) * per;
        }
    const double free = disk_free_bytes(dir);
    if (free < need) {
        say("\n  Problem: the copy needs " + gb::disk(need) + " beside the file, and the disk has " + gb::disk(free) +
            " free. Nothing was changed.");
        return false;
    }
    std::map<std::string, int64_t> at;
    for (const auto& [g, names] : rows) at[g] = 0;
    for (const auto& fname : c.input) {
        h5::Id fi = open_chunk(fname);
        for (auto& [g, a] : at) {
            if (!in_chunk(fname, [&] { return h5::exists(fi, g); })) continue;
            std::vector<uint64_t> ids;
            in_chunk(fname, [&] {
                h5::Id d = h5::open_dataset(fi, g + "/ParticleIDs");
                ids.resize(size_t(h5::shape_of(d).rows()));
                h5::read_rows(d, 0, ids.size(), H5T_NATIVE_UINT64, ids.data());
            });
            const bool same = on_disk([&] {
                h5::Id d = h5::open_dataset(fold, g + "/ParticleIDs");
                const int64_t have = int64_t(h5::shape_of(d).rows());
                if (a + int64_t(ids.size()) > have) return false;
                std::vector<uint64_t> old(ids.size());
                h5::read_rows(d, hsize_t(a), old.size(), H5T_NATIVE_UINT64, old.data());
                return old == ids;
            });
            if (!same) {
                say("\n  Problem: the particles of " + name_of(fname) + " are not the ones at row " + std::to_string(a) +
                    " of " + name_of(output) + " (other IDs or another order): these chunks are not the ones it was "
                    "merged from. Nothing was changed.");
                return false;
            }
            a += int64_t(ids.size());
        }
    }
    {
        h5::Id fo = on_disk([&] { return h5::create_file(partial); });
        on_disk([&] {
            h5::copy_attrs(fold, fo);
            for (const auto& name : h5::members(fold)) {
                if (!is_info_group(name)) {   // Header, Config, Parameters: as they are
                    h5::copy_object(fold, name, fo, name);
                    continue;
                }
                h5::Id src = h5::open_group(fold, name);
                h5::Id group = h5::create_group(fo, name);
                h5::copy_attrs(src, group);
                for (const auto& d : h5::members(src)) {
                    if (h5::is_dataset(src, d)) copy_laid_out(src, d, group);
                    else h5::copy_object(src, d, group, d);
                }
            }
        });
        struct New {
            h5::Id dset, native;
        };
        std::map<std::string, std::map<std::string, New>> news;
        std::vector<h5::Id> groups;
        for (const auto& [g, names] : rows) {
            h5::Id group = on_disk([&] { return h5::require_group(fo, g); });
            for (const auto& [n, e] : todo[g]) {
                New nw;
                nw.dset = create_extra(group, g, n, hsize_t(count[g]), e);
                nw.native = native_of(e.type);
                news[g][n] = std::move(nw);
            }
            groups.push_back(std::move(group));
        }
        for (auto& [g, a] : at) a = 0;
        std::vector<unsigned char> buf;
        for (size_t idx = 0; idx < c.input.size(); idx++) {
            const std::string& fname = c.input[idx];
            say("  [" + std::to_string(idx + 1) + "/" + std::to_string(c.input.size()) + "] Reading " + name_of(fname) +
                "...");
            h5::Id fi = open_chunk(fname);
            for (auto& [g, a] : at) {
                if (!in_chunk(fname, [&] { return h5::exists(fi, g); })) continue;
                hsize_t n = 0;
                for (auto& [name, nw] : news[g]) {
                    hsize_t data_rows = 0;
                    h5::Id d = in_chunk(fname, [&] {
                        n = chunk_particles(fi, g);
                        h5::Id x = h5::open_dataset(fi, g + "/" + name);
                        data_rows = h5::shape_of(x).rows();
                        return x;
                    });
                    if (data_rows != n)
                        throw ChunkError("Error: " + name_of(fname) + " holds " + std::to_string(data_rows) + " rows of " +
                                         g + "/" + name + ", its particles " + std::to_string(n) + ".");
                    if (a + int64_t(n) > count[g])
                        throw ChunkError("Error: " + name_of(fname) + " holds more particles than when they were "
                                         "compared.");
                    for (hsize_t i = 0; i < n; i += kBlock) {
                        const hsize_t m = std::min(kBlock, n - i);
                        in_chunk(fname, [&] {
                            merged_values(d, i, m, Op::Power, h, todo[g].at(name).power, nw.native, buf);
                        });
                        on_disk([&] { h5::write_rows(nw.dset, hsize_t(a) + i, m, nw.native, buf.data()); });
                    }
                }
                a += int64_t(n);
            }
        }
        std::vector<std::string> lost;
        for (const auto& [g, a] : at)
            if (a != count[g]) lost.push_back(g);
        if (!lost.empty())
            throw ChunkError("Error: the chunks hold fewer particles of " + join_list(lost, ", ") +
                             " than when they were compared.");
        for (auto& [g, m] : news)
            for (auto& [n, nw] : m)
                if (!nw.dset.close()) throw DiskError("Unable to close a dataset: " + h5::error_text());
        for (auto& g : groups) g.close();
        if (!fo.close()) throw DiskError("Unable to close the file: " + h5::error_text());
    }
    const std::string differs = on_disk([&] {
        h5::Id fnew = h5::open_file(partial);
        return same_datasets(fold, fnew);
    });
    if (!differs.empty()) {
        say("\n  Problem: " + differs + " did not come through the copy bit for bit. Nothing was changed.");
        return false;
    }
    fold.close();
#ifdef __APPLE__
    const int64_t at_ns = int64_t(stamp.st_atimespec.tv_sec) * 1000000000 + stamp.st_atimespec.tv_nsec;
    const int64_t mt_ns = int64_t(stamp.st_mtimespec.tv_sec) * 1000000000 + stamp.st_mtimespec.tv_nsec;
#else
    const int64_t at_ns = int64_t(stamp.st_atim.tv_sec) * 1000000000 + stamp.st_atim.tv_nsec;
    const int64_t mt_ns = int64_t(stamp.st_mtim.tv_sec) * 1000000000 + stamp.st_mtim.tv_nsec;
#endif
    set_file_times(partial, at_ns, mt_ns);   // before the name: never a new time on show
    if (!put(partial, output)) return false;
    say("\n  Added to: " + output);
    const auto unmarked = grown_input(dir, output, {int64_t(stamp.st_size), mt_ns});
    say("  Positions, velocities and IDs are the file's own, bit for bit, and it keeps its time stamp: the grids built "
        "from it stay current.\n  The file is larger now: the programs' cached tessellations of this snapshot are "
        "built anew once (the old ones can be deleted), and a killed run of it can no longer --resume.");
    if (!unmarked.empty())
        say("  WARNING: the run record of " + join_list(unmarked, ", ") + " could not be changed: the next run makes these grids again.");
    return true;
}

std::optional<bool> add_snapshot_fields(int snap, int num_subfiles, const std::string& base) {
    const std::string s = snap3(snap), dir = join(base, "snapdir_" + s), output = join(dir, "combined_" + s + ".hdf5");
    say("\n" + kBar);
    say("Adding the other particle fields to snapshot " + s);
    say("Directory: " + dir);
    const std::string partial = partial_of(output);
    std::optional<bool> ok = false;
    try {
        ok = add_fields_body(s, dir, output, partial, num_subfiles);
    } catch (const ChunkError& e) {
        chunk_problem(e, name_of(output));
    } catch (const std::exception& e) {   // the combined file or the disk, not a chunk
        say("\nError: could not read " + name_of(output) + " or write its copy " + name_of(partial) + ": " + e.what() +
            "\n  Nothing was changed.");
    }
    unlink_partial(partial);
    say(kBar);
    return ok;
}

// ------------------------------------------------------------------ --verify
struct VerifyResult {
    std::optional<bool> same = false;   // none: no chunk left to compare with
    std::vector<std::string> chunks;
};

VerifyResult verify_body(const std::string& s, const std::string& dir, const std::string& output, int num_subfiles, bool drop_types) {
    VerifyResult vr;
    if (!fs::exists(output)) {
        say("  Problem: there is no " + name_of(output) + " to compare.");
        return vr;
    }
    const Chunks c = snapshot_chunks(s, dir, num_subfiles);
    if (c.found.empty()) {
        say("  No chunk of snapshot " + s + " is left: nothing to compare " + name_of(output) +
            " with (and nothing to delete).");
        vr.same = std::nullopt;
        return vr;
    }
    vr.chunks = c.input;
    bool missing = false;
    for (const auto& f : c.input) missing |= !fs::exists(f);
    if (missing) {
        report_missing(c.input, c.n_header, name_of(output));
        return vr;
    }
    // the first chunk's header
    struct FirstHeader {
        std::map<std::string, std::vector<double>> f;
        std::map<std::string, std::vector<int64_t>> i;
    } first;
    {
        h5::Id f = open_chunk(c.input[0]);
        in_chunk(c.input[0], [&] {
            h5::Id hd = h5::open_group(f, "Header");
            for (const char* k : {"BoxSize", "Redshift", "Time", "MassTable"})
                if (h5::has_attr(hd, k)) first.f[k] = h5::attr_doubles(hd, k);
            for (const char* k : {"NumPart_Total", "NumPart_Total_HighWord"})
                if (h5::has_attr(hd, k)) first.i[k] = h5::attr_ints(hd, k);
        });
    }
    std::vector<std::string> problems;
    h5::Id fm = on_disk([&] { return h5::open_file(output); });
    h5::Id head = on_disk([&] { return h5::open_group(fm, "Header"); });
    const double h = on_disk([&] {
        return h5::has_attr(head, "HFreeUnits") ? h5::attr_doubles(head, "HFreeUnits").at(0) : 0.0;
    });
    if (h == 0.0) {   // such a file has its positions and box over h and its masses not
        say("  Problem: " + name_of(output) + " has no 'HFreeUnits' marker (a merge from before the unit conversion): "
            "not compared. Merge the snapshot anew.");
        return vr;
    }
    for (const auto& [key, per_h] : std::vector<std::pair<std::string, bool>>{{"BoxSize", true}, {"Redshift", false},
                                                                              {"Time", false}}) {
        if (!first.f.count(key)) continue;
        const double want = first.f[key].at(0) / (per_h ? h : 1.0);
        if (!on_disk([&] { return h5::has_attr(head, key); })) {
            problems.push_back("the header has no " + key);
            continue;
        }
        const double have = on_disk([&] { return h5::attr_doubles(head, key).at(0); });
        if (!(std::fabs(have - want) <= 1e-12 * std::max(1.0, std::fabs(want))))
            problems.push_back("the header's " + key + " is " + fmt_g(have, 10) + ", the chunks give " + fmt_g(want, 10));
    }
    if (first.f.count("MassTable")) {
        std::vector<double> table = first.f["MassTable"];
        for (auto& m : table) m /= h;
        bool ok = on_disk([&] { return h5::has_attr(head, "MassTable"); });
        if (ok) {
            const auto have = on_disk([&] { return h5::attr_doubles(head, "MassTable"); });
            ok = have.size() == table.size();
            for (size_t i = 0; ok && i < table.size(); i++)
                ok = std::fabs(have[i] - table[i]) <= 1e-12 * std::fabs(table[i]);
        }
        if (!ok) problems.push_back("the header's MassTable is not the chunks' over h");
    }
    // the particles the chunks' own header counts, type by type
    const auto low = first.i.count("NumPart_Total") ? first.i["NumPart_Total"] : std::vector<int64_t>{};
    const auto high = first.i.count("NumPart_Total_HighWord") ? first.i["NumPart_Total_HighWord"] : std::vector<int64_t>{};
    std::vector<int64_t> promised;
    for (size_t t = 0; t < low.size(); t++) promised.push_back(low[t] + (t < high.size() ? high[t] << 32 : 0));
    std::vector<std::string> others;
    for (size_t t = 0; t < promised.size(); t++)
        if (promised[t] && !is_info_group("PartType" + std::to_string(t))) others.push_back(not_carried(promised[t], t));
    if (!drop_types) problems.insert(problems.end(), others.begin(), others.end());
    std::map<std::string, Extras> extras;
    std::map<std::string, int64_t> at;
    for (const auto& gi : datasets_info()) {
        extras[gi.group] = extra_fields(c.input, gi);
        at[gi.group] = 0;
    }
    std::set<std::string> absent;   // the chunks' datasets the file does not carry at all
    std::vector<unsigned char> want, have;
    for (size_t idx = 0; idx < c.input.size(); idx++) {
        const std::string& fname = c.input[idx];
        std::vector<std::string> bad;
        h5::Id fi = open_chunk(fname);
        for (const auto& gi : datasets_info()) {
            const std::string& g = gi.group;
            if (!in_chunk(fname, [&] { return h5::exists(fi, g); })) continue;
            hsize_t n = 0;
            std::vector<std::pair<std::string, h5::Shape>> names;
            in_chunk(fname, [&] {
                n = chunk_particles(fi, g);
                h5::Id grp = h5::open_group(fi, g);
                for (const auto& nm : h5::members(grp))
                    if (h5::is_dataset(grp, nm)) {
                        h5::Id d = h5::open_dataset(grp, nm);
                        names.emplace_back(nm, h5::shape_of(d));
                    }
            });
            for (const auto& [name, shape] : names) {
                if (shape.scalar()) {
                    bad.push_back(g + "/" + name + " is no per-particle dataset: a merged snapshot does not carry it");
                    continue;
                }
                if (!on_disk([&] { return h5::exists(fm, g) && h5::exists(fm, g + "/" + name); })) {
                    absent.insert(g + "/" + name);
                    continue;
                }
                h5::Id merged = on_disk([&] { return h5::open_dataset(fm, g + "/" + name); });
                const auto ms = on_disk([&] { return h5::shape_of(merged); });
                if (shape.rows() != n) {
                    bad.push_back(g + "/" + name + " holds " + std::to_string(shape.rows()) + " rows, the chunk's particles " +
                                  std::to_string(n));
                    continue;
                }
                if (hsize_t(at[g]) + n > ms.rows()) {
                    bad.push_back(g + "/" + name + " has " + std::to_string(ms.rows()) + " rows, the chunks hold more");
                    continue;
                }
                h5::Id mt = on_disk([&] { return native_of(h5::type_of(merged)); });
                h5::Id d = in_chunk(fname, [&] { return h5::open_dataset(fi, g + "/" + name); });
                const size_t mrow = size_t(h5::type_size(mt) * (ms.scalar() ? 1 : ms.row_elems()));
                for (hsize_t i = 0; i < n; i += kBlock) {
                    const hsize_t m = std::min(kBlock, n - i);
                    in_chunk(fname, [&] {
                        merged_values(d, i, m, op_of(name, extras[g]), h, power_of(name, extras[g]), mt, want);
                    });
                    want.resize(size_t(m) * size_t(h5::type_size(mt)) * size_t(shape.row_elems()));
                    have.assign(std::max<size_t>(1, size_t(m) * mrow), 0);
                    on_disk([&] { h5::read_rows(merged, hsize_t(at[g]) + i, m, mt, have.data()); });
                    have.resize(size_t(m) * mrow);
                    if (have != want) {
                        bad.push_back(g + "/" + name + " differs within rows " + std::to_string(hsize_t(at[g]) + i) +
                                      " to " + std::to_string(hsize_t(at[g]) + i + m));
                        break;
                    }
                }
            }
            at[g] += int64_t(n);
        }
        say("  [" + std::to_string(idx + 1) + "/" + std::to_string(c.input.size()) + "] " + name_of(fname) + ": " +
            (bad.empty() ? std::string("the same") + (absent.empty() ? "" : " (in what the file carries)")
                         : join_list(bad, "; ")));
        for (const auto& b : bad) problems.push_back(name_of(fname) + ": " + b);
    }
    if (!absent.empty())
        problems.push_back(name_of(output) + " does not carry " + join_list({absent.begin(), absent.end()}, ", "));
    std::vector<std::pair<std::string, std::vector<std::string>>> carried;
    on_disk([&] {
        for (const auto& gi : datasets_info()) {
            const std::string& g = gi.group;
            const int t = type_index(g);
            if (size_t(t) < promised.size() && promised[size_t(t)] != at[g])
                problems.push_back("the chunks' header counts " + std::to_string(promised[size_t(t)]) +
                                   " particles of type " + std::to_string(t) + ", the chunks hold " + std::to_string(at[g]));
            if (!h5::exists(fm, g)) continue;
            h5::Id grp = h5::open_group(fm, g);
            for (const auto& nm : h5::members(grp)) {
                if (!h5::is_dataset(grp, nm)) continue;
                h5::Id d = h5::open_dataset(grp, nm);
                const auto sh = h5::shape_of(d);
                if (sh.scalar() || int64_t(sh.rows()) != at[g])
                    problems.push_back(g + "/" + nm + " has " + (sh.scalar() ? std::string("no") : std::to_string(sh.rows())) +
                                       " rows, the chunks hold " + std::to_string(at[g]) + " particles");
            }
            int64_t total = -1;
            if (h5::has_attr(head, "NumPart_Total")) total = h5::attr_ints(head, "NumPart_Total").at(size_t(t));
            if (total != at[g])
                problems.push_back("the header counts " + (total >= 0 ? std::to_string(total) : std::string("no")) +
                                   " particles of type " + std::to_string(t) + ", the chunks hold " + std::to_string(at[g]));
        }
        for (const auto& gi : datasets_info())
            if (h5::exists(fm, gi.group)) {
                h5::Id grp = h5::open_group(fm, gi.group);
                carried.emplace_back(gi.group, h5::members(grp));
            }
    });
    const std::string n_chunks = std::to_string(c.input.size());
    if (!problems.empty()) {
        say("\n  NOT the same: " + name_of(output) + " does not hold everything its " + n_chunks + " chunks do.");
        for (size_t i = 0; i < problems.size() && i < 12; i++) say("    " + problems[i]);
        if (problems.size() > 12) say("    ... and " + std::to_string(problems.size() - 12) + " more");
        if (!absent.empty()) say("  --add-fields puts them into the file.");
    } else {
        std::vector<std::string> parts;
        for (const auto& [g, v] : carried) parts.push_back(g + ": " + std::to_string(at[g]) + " particles, " + join_list(v, ", "));
        say("\n  VERIFIED: " + name_of(output) + " holds everything " + (others.empty() ? "" : "else ") + "its " + n_chunks +
            " chunks do, in their order (" + join_list(parts, "; ") + "); positions in the file's precision.");
        for (const auto& o : others) say("  " + o);
    }
    vr.same = problems.empty();
    return vr;
}

// 'same', 'no chunks', or what did not come out, in the words of the run's summary
std::string verify_snapshot(int snap, int num_subfiles, const std::string& base, bool del, bool drop_types) {
    const std::string s = snap3(snap), dir = join(base, "snapdir_" + s), output = join(dir, "combined_" + s + ".hdf5");
    say("\n" + kBar);
    say("Comparing snapshot " + s + " with its chunks");
    say("Directory: " + dir);
    VerifyResult vr;
    try {
        vr = verify_body(s, dir, output, num_subfiles, drop_types);
    } catch (const ChunkError& e) {
        chunk_problem(e, name_of(output));
        vr.same = false;
    } catch (const std::exception& e) {   // the combined file, not a chunk
        say("\n  Problem: " + name_of(output) + " cannot be read: " + e.what());
        vr.same = false;
    }
    std::string status = !vr.same ? "no chunks" : *vr.same ? "same" : "not verified against its chunks";
    if (del && vr.same && *vr.same) {
        try {
            const std::string err = flush_path(output);   // its bytes on the disk itself before its sources go
            if (!err.empty()) throw DiskError(err);
            delete_chunks(vr.chunks, true, "snapshot");
        } catch (const DiskError& e) {
            say("  Problem: the chunks of snapshot " + s + " could not be deleted: " + e.what());
            status = "its chunks could not be deleted";
        }
    } else if (del && vr.same && !*vr.same) {
        say("  NOT deleting the chunks of snapshot " + s + ".");
    }
    say(kBar);
    return status;
}

// ------------------------------------------------------------------ group catalogues and trees
struct Column {
    std::vector<hsize_t> tail;
    h5::Id type;
};
using Columns = std::vector<std::pair<std::string, Column>>;   // name order

// The columns of the first chunk that has the group (zero-row chunks may lack datasets or the group).
Columns collect_columns(const std::vector<std::string>& chunks, const std::string& group_path) {
    Columns cols;
    for (const auto& path : chunks) {
        h5::Id f = open_chunk(path);
        in_chunk(path, [&] {
            if (!group_path.empty() && !h5::is_group(f, group_path)) return;
            h5::Id src = h5::open_group(f, group_path.empty() ? "/" : group_path);
            for (const auto& n : h5::members(src))
                if (h5::is_dataset(src, n)) {
                    h5::Id d = h5::open_dataset(src, n);
                    cols.emplace_back(n, Column{h5::shape_of(d).tail(), h5::type_of(d)});
                }
        });
        if (!cols.empty()) break;
    }
    return cols;
}

// Concatenate the columns across the chunks in order, dividing the kHDivide ones by h (float64, stored in the source
// type; marker attribute 'divided_by_h' = h). {name: rows written}.
std::map<std::string, int64_t> concat_datasets(hid_t out_group, const Columns& columns,
                                               const std::vector<std::string>& chunks, double h,
                                               const std::string& group_path) {
    // the rows first: each column is written at its full size, in one piece
    std::map<std::string, hsize_t> total;
    for (const auto& [n, c] : columns) total[n] = 0;
    for (const auto& path : chunks) {
        h5::Id f = open_chunk(path);
        in_chunk(path, [&] {
            if (!group_path.empty() && !h5::is_group(f, group_path)) return;
            h5::Id src = h5::open_group(f, group_path.empty() ? "/" : group_path);
            for (auto& [n, r] : total)
                if (h5::exists(src, n)) {
                    h5::Id d = h5::open_dataset(src, n);
                    r += h5::shape_of(d).rows();
                }
        });
    }
    struct Out {
        h5::Id dset, native;
        bool convert = false;
        hsize_t written = 0;
    };
    std::map<std::string, Out> outs;
    for (const auto& [name, col] : columns) {
        std::vector<hsize_t> dims = {total[name]};
        dims.insert(dims.end(), col.tail.begin(), col.tail.end());
        Out o;
        o.dset = on_disk([&] { return h5::create_dataset(out_group, name, col.type, dims); });
        o.native = native_of(col.type);
        o.convert = kHDivide.count(name) > 0;
        if (o.convert && !h5::is_float(col.type)) {
            say("  WARNING: " + name + " is marked for h-conversion but stored as " + np_dtype_name(col.type) +
                "; copied raw");
            o.convert = false;
        } else if (o.convert) {
            on_disk([&] { h5::set_attr_f64(o.dset, "divided_by_h", h); });
        } else if (!kHNone.count(name)) {
            say("  WARNING: column " + name + " is in neither unit map -- copied RAW (ckpc/h?); classify it in "
                "src/analysis/tool_merge.cc before trusting its values");
        }
        outs[name] = std::move(o);
    }
    std::vector<unsigned char> buf;
    for (size_t idx = 0; idx < chunks.size(); idx++) {
        const std::string& path = chunks[idx];
        say("  [" + std::to_string(idx + 1) + "/" + std::to_string(chunks.size()) + "] " + name_of(path));
        h5::Id f = open_chunk(path);
        const bool has = in_chunk(path, [&] { return group_path.empty() || h5::is_group(f, group_path); });
        if (!has) continue;   // a chunk with zero groups/subhalos has no such group at all
        h5::Id src = in_chunk(path, [&] { return h5::open_group(f, group_path.empty() ? "/" : group_path); });
        for (const auto& [name, col] : columns) {
            Out& o = outs[name];
            if (!in_chunk(path, [&] { return h5::exists(src, name); })) continue;
            h5::Id d = in_chunk(path, [&] { return h5::open_dataset(src, name); });
            const hsize_t rows = in_chunk(path, [&] { return h5::shape_of(d).rows(); });
            if (o.written + rows > total[name])
                throw ChunkError("Error: " + name_of(path) + " holds more rows of " + name + " than when the merge "
                                 "began.\n  No combined file was written.");
            for (hsize_t i = 0; i < rows; i += kBlock) {
                const hsize_t m = std::min(kBlock, rows - i);
                in_chunk(path, [&] {
                    if (o.convert) {   // (x as float64 / h) in the column's type
                        const auto sh = h5::shape_of(d);
                        const size_t elems = size_t(m * sh.row_elems());
                        std::vector<double> v(elems);
                        h5::read_rows(d, i, m, H5T_NATIVE_DOUBLE, v.data());
                        for (auto& x : v) x /= h;
                        buf.assign(std::max<size_t>(1, elems * h5::type_size(o.native)), 0);
                        if (h5::type_size(o.native) == 4) {
                            auto* p = reinterpret_cast<float*>(buf.data());
                            for (size_t k = 0; k < elems; k++) p[k] = float(v[k]);
                        } else {
                            std::memcpy(buf.data(), v.data(), elems * 8);
                        }
                    } else {
                        merged_values(d, i, m, Op::AsIs, h, std::nullopt, o.native, buf);
                    }
                });
                on_disk([&] { h5::write_rows(o.dset, o.written + i, m, o.native, buf.data()); });
            }
            o.written += rows;
        }
    }
    std::map<std::string, int64_t> written;
    for (auto& [name, o] : outs) {
        if (!o.dset.close()) throw DiskError("Unable to close a dataset: " + h5::error_text());
        written[name] = int64_t(o.written);
    }
    return written;
}

bool merge_groupcat_body(const std::string& s, const std::string& gdir, const std::string& output, bool del) {
    const std::string partial = partial_of(output);
    const auto found = sorted_chunks(gdir, "fof_subhalo_tab_" + s + ".");
    if (found.empty() && fs::exists(output)) {
        say("  " + name_of(output) + " already exists and no chunks are left: nothing to merge");
        return true;
    }
    const auto n_header = expected_chunks(found, "NumFiles");
    std::vector<std::string> chunks;
    if (n_header && *n_header)
        for (int64_t i = 0; i < *n_header; i++)
            chunks.push_back(join(gdir, "fof_subhalo_tab_" + s + "." + std::to_string(i) + ".hdf5"));
    else
        chunks = found;
    say("Merging group catalog " + s + ": " + std::to_string(chunks.size()) + " chunk(s)");
    bool missing = chunks.empty();
    for (const auto& f : chunks) missing |= !fs::exists(f);
    if (missing) {
        report_missing(chunks, n_header);
        return false;
    }
    std::map<std::string, std::map<std::string, int64_t>> rows;
    int64_t n_g = 0, n_s = 0, expected_g = 0, expected_s = 0;
    try {
        h5::Id fo = on_disk([&] { return h5::create_file(partial); });
        double h = 0;
        {
            h5::Id first = open_chunk(chunks[0]);
            in_chunk(chunks[0], [&] {
                for (const auto& name : h5::members(first))
                    if (name != "Group" && name != "Subhalo") on_disk([&] { h5::copy_object(first, name, fo, name); });
                h5::Id hd = h5::open_group(first, "Header");
                expected_g = h5::attr_ints(hd, "Ngroups_Total").at(0);
                expected_s = h5::attr_ints(hd, "Nsubgroups_Total").at(0);
                h = h5::attr_doubles(hd, "HubbleParam").at(0);
            });
        }
        for (const char* grp : {"Group", "Subhalo"}) {
            const Columns columns = collect_columns(chunks, grp);
            if (columns.empty()) {
                rows[grp] = {};
                continue;
            }
            h5::Id g = on_disk([&] { return h5::create_group(fo, grp); });
            rows[grp] = concat_datasets(g, columns, chunks, h, grp);
        }
        for (const auto& [n, r] : rows["Group"]) n_g = std::max(n_g, r);
        for (const auto& [n, r] : rows["Subhalo"]) n_s = std::max(n_s, r);
        on_disk([&] {
            h5::Id hd = h5::open_group(fo, "Header");
            h5::set_attr_i64(hd, "Ngroups_ThisFile", n_g);
            h5::set_attr_i64(hd, "Nsubgroups_ThisFile", n_s);
            h5::set_attr_i64(hd, "NumFiles", 1);
            auto box = h5::attr_doubles(hd, "BoxSize");
            const auto dims = h5::attr_dims(hd, "BoxSize");
            for (auto& b : box) b /= h;
            h5::set_attr_f64(hd, "BoxSize", box, dims);
            h5::set_attr_f64(hd, "HFreeUnits", h);
        });
        if (!fo.close()) throw DiskError("Unable to close the file: " + h5::error_text());
    } catch (const ChunkError&) {
        unlink_partial(partial);
        throw;
    } catch (const DiskError& e) {
        unlink_partial(partial);
        say("\nError: could not write " + partial + ": " + std::string(e.what()) + "\n  No combined file was written.");
        return false;
    }
    bool verified = n_g == expected_g && n_s == expected_s;
    for (const auto& [n, r] : rows["Group"]) verified &= r == 0 || r == n_g;
    for (const auto& [n, r] : rows["Subhalo"]) verified &= r == 0 || r == n_s;
    say("  Groups: " + std::to_string(n_g) + "/" + std::to_string(expected_g) + "  Subhalos: " + std::to_string(n_s) +
        "/" + std::to_string(expected_s) + "  (" + (verified ? "verified" : "MISMATCH") + ")");
    if (!verified) {
        unlink_partial(partial);
        say("  No combined file was written: the chunks do not hold what the header promises.");
        return false;
    }
    if (!put(partial, output)) return false;
    say("  Saved: " + output);
    if (del) delete_chunks(chunks, verified, "group catalog");
    return true;
}

bool merge_groupcat(int snap, const std::string& base, bool del) {
    const std::string s = snap3(snap), gdir = join(base, "groups_" + s);
    const std::string output = join(gdir, "combined_fof_subhalo_tab_" + s + ".hdf5");
    say("\n" + kBar);
    bool ok = false;
    try {
        ok = merge_groupcat_body(s, gdir, output, del);
    } catch (const ChunkError& e) {
        say("\n" + std::string(e.what()));
    }
    say(kBar);
    return ok;
}

std::vector<std::string> glob2(const std::string& base, const std::string& dir_prefix, const std::string& file_prefix,
                               const std::string& file_suffix) {
    // base/<dir_prefix>*/<file_prefix>*<file_suffix>
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& d : fs::directory_iterator(base, ec)) {
        const std::string dn = d.path().filename().generic_string();
        if (!starts_with(dn, dir_prefix)) continue;
        std::error_code e2;
        for (const auto& f : fs::directory_iterator(d.path(), e2)) {
            const std::string fn = f.path().filename().generic_string();
            if (starts_with(fn, file_prefix) && ends_with(fn, file_suffix) &&
                fn.size() >= file_prefix.size() + file_suffix.size())
                out.push_back(join(join(base, dn), fn));
        }
    }
    return out;
}

// HubbleParam from any header on disk (tree chunks carry no cosmology header).
double find_h(const std::string& base, double fallback) {
    std::vector<std::string> cands = glob2(base, "groups_", "fof_subhalo_tab_", ".hdf5");
    for (const auto& v : {glob2(base, "snapdir_", "combined_", ".hdf5"), glob2(base, "snapdir_", "snap_", ".hdf5")})
        cands.insert(cands.end(), v.begin(), v.end());
    for (const char* n : {"combined_ics.hdf5", "ics.hdf5"})
        if (fs::exists(join(base, n))) cands.push_back(join(base, n));
    for (const auto& p : cands) {
        try {
            h5::Id f = h5::open_file(p);
            h5::Id hd = h5::open_group(f, "Header");
            return h5::attr_doubles(hd, "HubbleParam").at(0);
        } catch (const std::exception&) {
        }
    }
    say("  WARNING: no header with HubbleParam under " + base + "; using h = " + py_float_repr(fallback));
    return fallback;
}

// the rows of a merged tree file; 0 when there is none that can be read
int64_t tree_rows(const std::string& path) {
    try {
        h5::Id f = h5::open_file(path);
        h5::Id d = h5::open_dataset(f, "SubhaloID");
        return int64_t(h5::shape_of(d).rows());
    } catch (const h5::Error&) {
        return 0;
    }
}

bool merge_trees(const std::string& base, bool del, double h_fallback) {
    const std::vector<std::string> cands = {join(base, "Merger Trees"), join(join(join(base, "postprocessing"), "trees"),
                                                                              "SubLink")};
    std::string tree_dir;
    for (const auto& c : cands)
        if (fs::is_directory(c) && !sorted_chunks(c, "tree_extended.").empty()) {
            tree_dir = c;
            break;
        }
    say("\n" + kBar);
    if (tree_dir.empty()) {
        for (const auto& c : cands)
            if (fs::exists(join(c, "combined_tree_extended.hdf5"))) {
                say("Merging trees: " + join(c, "combined_tree_extended.hdf5") +
                    " already exists and no chunks are left: nothing to merge");
                say(kBar);
                return true;
            }
        say("Merging trees: no tree_extended.*.hdf5 under " + py_path(base) + " (download_snapshots.sh -t), nothing merged");
        say(kBar);
        return false;
    }
    std::vector<long long> numbers;
    const auto chunks = sorted_chunks(tree_dir, "tree_extended.", &numbers);
    const std::string output = join(tree_dir, "combined_tree_extended.hdf5");
    const double h = find_h(base, h_fallback);
    say("Merging SubLink trees: " + std::to_string(chunks.size()) + " chunk(s) in " + tree_dir + " (h = " +
        py_float_repr(h) + ")");
    // the tree chunks carry no count of themselves: a gap in their numbers is caught, or a merged file with more rows; a last
    // one that never came is not
    std::vector<std::string> gaps;
    size_t at = 0;
    for (long long k = 0; k < numbers.back() && gaps.size() < 12; k++)
        if (numbers[at] == k) at++;
        else gaps.push_back(std::to_string(k));
    if (!gaps.empty()) {
        if (size_t(numbers.back()) + 1 > numbers.size() + gaps.size()) gaps.push_back("...");
        say("\nProblem: tree chunk(s) " + join_list(gaps, ", ") + " missing: the last one there is " + std::to_string(numbers.back()) +
            ".\n  Nothing was merged and no chunk was deleted. " +
            (fs::exists(output) ? name_of(output) + " is there and stays as it is."
                                : std::string("Run the download again (it fetches what is missing).")));
        say(kBar);
        return false;
    }
    const std::string partial = partial_of(output);
    int64_t expected = 0;
    std::map<std::string, int64_t> written;
    try {
        for (const auto& p : chunks) {
            h5::Id f = open_chunk(p);
            expected += in_chunk(p, [&] {
                h5::Id d = h5::open_dataset(f, "SubhaloID");
                return int64_t(h5::shape_of(d).rows());
            });
        }
        if (const int64_t have = tree_rows(output); have > expected) {
            unlink_partial(partial);
            say("\nProblem: the " + name_of(output) + " there holds " + std::to_string(have) + " tree rows, the " +
                std::to_string(chunks.size()) + " chunk(s) " + std::to_string(expected) + ": not every chunk is there.\n"
                "  Nothing was changed, no chunk was deleted.");
            say(kBar);
            return false;
        }
        h5::Id fo = on_disk([&] { return h5::create_file(partial); });
        {
            h5::Id first = open_chunk(chunks[0]);
            in_chunk(chunks[0], [&] {
                for (const auto& name : h5::members(first))
                    if (!h5::is_dataset(first, name)) on_disk([&] { h5::copy_object(first, name, fo, name); });
            });
        }
        on_disk([&] { h5::set_attr_f64(fo, "HFreeUnits", h); });
        const Columns columns = collect_columns(chunks, "");
        h5::Id root = on_disk([&] { return h5::open_group(fo, "/"); });
        written = concat_datasets(root, columns, chunks, h, "");
        root.close();
        if (!fo.close()) throw DiskError("Unable to close the file: " + h5::error_text());
    } catch (const ChunkError& e) {
        unlink_partial(partial);
        say("\n" + std::string(e.what()));
        say(kBar);
        return false;
    } catch (const DiskError& e) {
        unlink_partial(partial);
        say("\nError: could not write " + partial + ": " + std::string(e.what()) + "\n  No combined file was written.");
        say(kBar);
        return false;
    }
    const int64_t n = written.count("SubhaloID") ? written["SubhaloID"] : 0;
    bool verified = n == expected;
    for (const auto& [k, v] : written) verified &= v == n;
    say("  Tree rows: " + std::to_string(n) + "/" + std::to_string(expected) + " across " +
        std::to_string(written.size()) + " columns (" + (verified ? "verified" : "MISMATCH") + ")");
    if (!verified) {
        unlink_partial(partial);
        say("  No combined file was written: the columns disagree on their row counts.");
        say(kBar);
        return false;
    }
    if (!put(partial, output)) {
        say(kBar);
        return false;
    }
    say("  Saved: " + output);
    if (del) delete_chunks(chunks, verified, "tree");
    say(kBar);
    return true;
}

// ------------------------------------------------------------------ initial conditions
// A TNG initial-conditions file from ckpc/h to h-removed ckpc: Coordinates and Header BoxSize over h (as in the merged
// snapshots: PS-DTFE's Lagrangian positions), MassTable over h, the file marked HFreeUnits = h. 0 when written.
int convert_ic_units(const std::string& input, const std::string& output) {
    try {
        h5::Id src = h5::open_file(input);
        h5::Id sh = h5::open_group(src, "Header");
        const double h = h5::attr_doubles(sh, "HubbleParam").at(0);
        if (!(0.5 < h && h < 1.0)) {
            std::cerr << "HubbleParam " << py_float_repr(h) << " looks wrong; refusing to convert." << std::endl;
            return 1;
        }
        h5::Id dst = h5::create_file(output, true);
        set_partial(output);
        for (const auto& name : h5::members(src)) h5::copy_object(src, name, dst, name);   // as they are
        h5::Id dh = h5::open_group(dst, "Header");
        auto box = h5::attr_doubles(sh, "BoxSize");
        const auto bdims = h5::attr_dims(sh, "BoxSize");
        for (auto& b : box) b /= h;
        h5::set_attr_f64(dh, "BoxSize", box, bdims);
        if (h5::has_attr(dh, "MassTable")) {   // 1e10 Msun/h -> 1e10 Msun, like the snapshots
            auto mt = h5::attr_doubles(dh, "MassTable");
            const auto mdims = h5::attr_dims(dh, "MassTable");
            for (auto& m : mt) m /= h;
            h5::set_attr_f64(dh, "MassTable", mt, mdims);
        }
        h5::set_attr_f64(dh, "HFreeUnits", h);   // marker: this file is h-free
        say("h = " + py_float_repr(h));
        const auto box_src = h5::attr_doubles(sh, "BoxSize"), box_dst = h5::attr_doubles(dh, "BoxSize");
        auto show = [](const std::vector<double>& v, bool scalar) {
            if (scalar && v.size() == 1) return py_float_repr(v[0]);
            std::string s = "[";
            for (size_t i = 0; i < v.size(); i++) s += (i ? " " : "") + py_float_repr(v[i]);
            return s + "]";
        };
        say("BoxSize: " + show(box_src, bdims.empty()) + " -> " + show(box_dst, bdims.empty()));
        // Coordinates rescaled in place, chunked: in float64, stored in their own type
        std::vector<double> v;
        for (const auto& grp : h5::members(dst)) {
            if (!starts_with(grp, "PartType")) continue;
            h5::Id c = h5::open_dataset(dst, grp + "/Coordinates");
            const auto shape = h5::shape_of(c);
            h5::Id nt = native_of(h5::type_of(c));
            const hsize_t n = shape.rows();
            std::vector<unsigned char> buf;
            for (hsize_t lo = 0; lo < n; lo += kIcChunk) {
                const hsize_t m = std::min(kIcChunk, n - lo);
                const size_t elems = size_t(m * shape.row_elems());
                v.resize(elems);
                h5::read_rows(c, lo, m, H5T_NATIVE_DOUBLE, v.data());
                for (auto& x : v) x /= h;
                if (h5::is_float(nt) && h5::type_size(nt) == 4) {
                    std::vector<float> f(elems);
                    for (size_t k = 0; k < elems; k++) f[k] = float(v[k]);
                    h5::write_rows(c, lo, m, H5T_NATIVE_FLOAT, f.data());
                } else {
                    h5::write_rows(c, lo, m, H5T_NATIVE_DOUBLE, v.data());
                }
            }
            say(grp + ": rescaled " + std::to_string(n) + " Coordinates by 1/h (Velocities/ParticleIDs untouched)");
        }
        dh.close();
        if (!dst.close()) throw h5::Error("Unable to close " + output + ": " + h5::error_text());
    } catch (const std::exception& e) {
        std::cerr << "lamina ics: " << e.what() << std::endl;
        return 1;
    }
    g_partial[0] = 0;
    say("wrote " + output);
    return 0;
}

bool convert_ics(const std::string& base, bool del) {
    const std::string output = join(base, "combined_ics.hdf5");
    say("\n" + kBar);
    if (fs::exists(output)) {
        say("ICs: " + output + " already exists, skipping");
        say(kBar);
        return true;
    }
    std::string raw;
    for (const char* n : {"ics.hdf5", "snap_ics.hdf5"})
        if (raw.empty() && fs::exists(join(base, n))) raw = join(base, n);
    if (raw.empty()) {
        say("ICs: no ics.hdf5 / snap_ics.hdf5 in " + py_path(base) + " (download_snapshots.sh -i), nothing converted");
        say(kBar);
        return false;
    }
    say("Converting ICs: " + raw + " -> " + output);
    const std::string partial = partial_of(output);   // the converter refuses a file that is there
    const int rc = convert_ic_units(raw, partial);
    set_partial(partial);
    // the final name only once the whole conversion succeeded
    const bool verified = rc == 0 && fs::is_regular_file(partial) && put(partial, output);
    unlink_partial(partial);
    if (del) delete_chunks({raw}, verified, "IC");
    if (!verified) say("  ICs conversion FAILED: no combined_ics.hdf5 was written");
    say(kBar);
    return verified;
}

void install_signals() {
#ifndef _WIN32
    std::signal(SIGXFSZ, SIG_IGN);   // a file size limit fails the write (reported), as in Python
#endif
    std::signal(SIGINT, signal_exit);
    std::signal(SIGTERM, signal_exit);
#ifndef _WIN32
    std::signal(SIGHUP, signal_exit);
#endif
}

std::string py_list(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "]";
}

}  // namespace

// A file whose close failed (a write error: the disk full, a file size limit) stays open inside the HDF5 library, and
// the library's own clean-up at exit then crashes on it (H5F__close_cb), turning the reported error's exit 1 into a
// segmentation fault. Every file here is closed explicitly, so the library is told not to tear down at exit.
static void no_hdf5_teardown() { H5dont_atexit(); }

int run_merge(int argc, char** argv) {
    no_hdf5_teardown();
    std::vector<int> snaps;
    std::string data_dir;
    int num_subfiles = 0;
    double hubble = kHValue;
    bool snapshots_too = false, groupcats = false, trees = false, ics = false, add_fields = false, verify = false,
         del = false, drop_types = false;
    po::options_description opts(
        "lamina merge -d DIR [options]\n\n"
        "Merge the downloaded chunks of a simulation into one combined_NNN.hdf5 per snapshot, without h, so that the chunks "
        "can go; also its group catalogues, trees and initial conditions (--groupcats, --trees, --ics).\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("snaps", po::value(&snaps)->multitoken(), "snapshot numbers to merge, space-separated (default: 0 4 17 33 50)")
        ("sim-dir,d", po::value(&data_dir), "the simulation's folder, which holds snapdir_NNN/ (required)")
        ("num-subfiles,n", po::value(&num_subfiles), "chunk files per snapshot (default: the header's count)")
        ("hubble", po::value(&hubble), "fallback h if the file header lacks HubbleParam (default: 0.6774)")
        ("snapshots-too", po::bool_switch(&snapshots_too), "with --groupcats/--trees/--ics: also merge the raw snapshots")
        ("groupcats", po::bool_switch(&groupcats), "merge the groups_NNN chunk files of the given snapshots")
        ("trees", po::bool_switch(&trees), "merge the SubLink tree_extended chunks (whole simulation)")
        ("ics", po::bool_switch(&ics), "convert ics.hdf5 -> combined_ics.hdf5 (whole simulation)")
        ("add-fields", po::bool_switch(&add_fields), "snapshots: add the chunks' other datasets to combined files that exist; "
                                                     "the chunks must still be there")
        ("verify", po::bool_switch(&verify), "snapshots: only compare each combined file with its chunks; exit 1 when one "
                                             "differs")
        ("delete-chunks", po::bool_switch(&del), "delete the chunk files after a merge or comparison that found every particle; "
                                                 "a snapshot's stay when they hold gas, stars or black holes, which are not merged")
        ("drop-other-types", po::bool_switch(&drop_types), "with --delete-chunks: delete them all the same, with these particles");
    po::options_description all;
    all.add(opts);
    po::positional_options_description pos;
    po::variables_map vm;
    if (!cli_parse("merge", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (data_dir.empty()) {
        std::cerr << "lamina merge: error: the following arguments are required: -d/--sim-dir" << std::endl;
        return 2;
    }
    const std::vector<int> snapshots = snaps.empty() ? kSnapshotNumbers : snaps;
    const bool other_modes = groupcats || trees || ics;
    if ((add_fields || verify) && other_modes) {
        std::cerr << "lamina merge: error: --add-fields and --verify work on snapshots alone: drop --groupcats / --trees "
                     "/ --ics" << std::endl;
        return 2;
    }
    if (drop_types && !del) {
        std::cerr << "lamina merge: error: --drop-other-types goes with --delete-chunks" << std::endl;
        return 2;
    }
    const bool do_snapshots = !other_modes || snapshots_too;
    h5::quiet();
    install_signals();

    say("\nHDF5 Snapshot Merger");
    say("Base directory: " + data_dir);
    if (do_snapshots || groupcats) say("Snapshots to process: " + py_list(snapshots));

    std::vector<std::string> failed, not_done, uncompared, no_source;
    if (add_fields || verify) {
        for (int n : snapshots) {
            std::optional<bool> added = true;
            if (add_fields) added = add_snapshot_fields(n, num_subfiles, data_dir);
            if (!added) {
                no_source.push_back(snap3(n));
            } else if (!*added) {
                not_done.push_back("not added: the other particle fields of snapshot " + snap3(n));
            } else if (verify || del) {   // a chunk is deleted only after the comparison
                const std::string status = verify_snapshot(n, num_subfiles, data_dir, del, drop_types);
                if (status == "no chunks") uncompared.push_back(snap3(n));
                else if (status != "same") not_done.push_back(status + ": snapshot " + snap3(n));
            }
        }
    } else if (do_snapshots) {
        for (int n : snapshots) {
            // h from the data itself when available; --hubble is only a fallback
            const std::string first = join(join(data_dir, "snapdir_" + snap3(n)), "snap_" + snap3(n) + ".0.hdf5");
            double h = hubble;
            if (fs::exists(first)) {
                try {
                    h5::Id f = open_chunk(first);
                    h = in_chunk(first, [&] {
                        h5::Id hd = h5::open_group(f, "Header");
                        return h5::has_attr(hd, "HubbleParam") ? h5::attr_doubles(hd, "HubbleParam").at(0) : hubble;
                    });
                } catch (const ChunkError& e) {
                    say("\n" + kBar + "\nProcessing snapshot " + snap3(n) + "\n" + e.what() + "\n" + kBar);
                    failed.push_back("snapshot " + snap3(n));
                    continue;
                }
            }
            bool kept = false;
            if (!merge_snapshot(n, num_subfiles, data_dir, h, del, drop_types, kept)) failed.push_back("snapshot " + snap3(n));
            else if (kept) not_done.push_back("merged, its chunks not deleted: snapshot " + snap3(n));
        }
    }
    if (groupcats)
        for (int n : snapshots)
            if (!merge_groupcat(n, data_dir, del)) failed.push_back("group catalogue " + snap3(n));
    if (trees && !merge_trees(data_dir, del, hubble)) failed.push_back("merger trees");
    if (ics && !convert_ics(data_dir, del)) failed.push_back("initial conditions");

    if (!no_source.empty()) say("\nNothing to add from, no chunks left: snapshot " + join_list(no_source, ", ") + ".");
    if (!uncompared.empty()) say("\nNot compared, no chunks left: snapshot " + join_list(uncompared, ", ") + ".");
    if (!failed.empty() || !not_done.empty()) {   // the launcher and shell chains see a failed step
        std::vector<std::string> parts;
        if (!failed.empty()) parts.push_back("no combined file for " + join_list(failed, ", "));
        parts.insert(parts.end(), not_done.begin(), not_done.end());
        say("\nDone, with problems: " + join_list(parts, "; ") + ".");
        return 1;
    }
    say("\nDone!");
    return 0;
}

int run_ics(int argc, char** argv) {
    no_hdf5_teardown();
    std::string input, output;
    po::options_description opts(
        "lamina ics <snap_ics.hdf5> <combined_ics.hdf5>\n\n"
        "Take h out of a TNG initial-conditions file: ckpc/h to ckpc.\n\n"
        "Options");
    opts.add_options()("help,h", "this help");
    po::options_description hidden;
    hidden.add_options()("input", po::value(&input))("output", po::value(&output));
    po::positional_options_description pos;
    pos.add("input", 1).add("output", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("ics", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (input.empty() || output.empty()) {
        std::cerr << "lamina ics: error: the following arguments are required: input, output" << std::endl;
        return 2;
    }
    h5::quiet();
    install_signals();
    return convert_ic_units(input, output);
}

}  // namespace lamina
