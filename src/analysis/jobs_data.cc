// The launcher's Data job (see jobs.h): runspec_data.py's DataSpec, getting a TNG simulation onto disk with
// download_snapshots.sh (snapshots, TNG's own fields, group catalogues, merger trees, initial conditions) and 'lamina merge'.
#include "../posix_compat.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <tuple>

#include "jobs.h"
#include "jobs_detail.h"
#include "proc.h"
#include "tng_columns.h"
#include "util.h"
#include "../env_knobs.h"
#include "../gb_units.h"

namespace lamina::jobs {

using namespace detail;
using runlog::py_strip;

namespace {

std::vector<std::string> list_dir(const std::string& d) {
    std::vector<std::string> out;
    if (DIR* dir = ::opendir(d.c_str())) {
        while (const dirent* e = ::readdir(dir)) {
            const std::string n = e->d_name;
            if (n != "." && n != "..") out.push_back(n);
        }
        ::closedir(dir);
    }
    return out;
}
// entries of d named <prefix>*<suffix> (a glob's single '*')
int64_t count_glob(const std::string& d, const std::string& prefix, const std::string& suffix) {
    int64_t n = 0;
    for (const auto& e : list_dir(d))
        if (e.size() >= prefix.size() + suffix.size() && e.compare(0, prefix.size(), prefix) == 0 &&
            e.compare(e.size() - suffix.size(), suffix.size(), suffix) == 0)
            n++;
    return n;
}
int64_t file_size(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 ? int64_t(st.st_size) : 0;
}

// a file that does not begin as HDF5, or ends before the place its first bytes name (a stopped download)
bool cut_short(const std::string& path) {
    unsigned char b[52] = {};
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(b), sizeof b);
    if (std::memcmp(b, "\211HDF\r\n\032\n", 8) != 0) return true;
    const int version = b[8];
    const size_t at = version == 0 ? 40 : version == 1 ? 44 : 28;           // the superblock's end-of-file address
    if (b[version < 2 ? 13 : 9] != 8 || version > 3) return false;
    uint64_t end = 0;
    for (int i = 7; i >= 0; i--) end = end << 8 | b[at + size_t(i)];
    return uint64_t(file_size(path)) < end;
}

// The chunks <prefix>N.hdf5 of a folder: how many there are, how many the first header that can be read says there are (a
// chunk cut short can't be), and whether each of those is there whole. Read again after a while or when the folder
// changed: a job asks many times for each change.
struct Chunks {
    int64_t there = 0, of = 0;
    bool whole = false;
};
Chunks chunks_in(const std::string& dir, const std::string& prefix, const char* count) {
    std::vector<std::string> files;
    for (const auto& e : list_dir(dir))
        if (e.size() >= prefix.size() + 5 && e.compare(0, prefix.size(), prefix) == 0 && e.compare(e.size() - 5, 5, ".hdf5") == 0)
            files.push_back(join(dir, e));
    if (files.empty()) return {};
    struct Kept {
        std::chrono::steady_clock::time_point at;
        int64_t changed;
        Chunks is;
    };
    static std::mutex m;
    static std::map<std::string, Kept> kept;
    struct stat st {};
    const int64_t changed = ::stat(dir.c_str(), &st) == 0 ? int64_t(st.st_mtime) : 0;
    const auto now = std::chrono::steady_clock::now();
    const std::string key = dir + "/" + prefix;
    const std::lock_guard<std::mutex> lock(m);
    if (const auto it = kept.find(key); it != kept.end() && it->second.is.there == int64_t(files.size()) &&
                                        it->second.changed == changed && now - it->second.at < std::chrono::seconds(5))
        return it->second.is;
    Chunks c;
    c.there = int64_t(files.size());
    std::sort(files.begin(), files.end());         // (a folder lists them in another order on another disk)
    for (size_t k = 0; k < files.size() && c.of == 0; k++) {
        c.of = int64_t(remembered_value(files[k], std::string("header-chunks:") + count, [file = files[k], count]() -> std::optional<double> {
                           const auto v = h5_attr(file, "Header", count);
                           if (!v && !h5_opens(file)) throw Unread{};
                           return v && !v->empty() ? std::optional(v->at(0)) : std::nullopt;
                       }).value_or(0));
        if (RememberedOnly::left()) break;         // (its header is still to be read)
    }
    c.whole = c.of > 0 && c.there >= c.of;
    if (c.whole) {                                 // (a stopped download leaves only the last ones it wrote short)
        std::vector<std::pair<int64_t, std::string>> last;
        for (const auto& f : files) last.emplace_back(::stat(f.c_str(), &st) == 0 ? -int64_t(st.st_mtime) : 0, f);
        std::sort(last.begin(), last.end());
        for (size_t k = 0; k < std::min<size_t>(last.size(), 64) && c.whole; k++) c.whole = !cut_short(last[k].second);
    }
    if (c.of > 0) kept[key] = {now, changed, c};
    return c;
}

std::string joined(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (size_t k = 0; k < v.size(); k++) out += (k ? sep : "") + v[k];
    return out;
}
std::optional<double> disk_free(const std::string& p) {     // shutil.disk_usage(p).free
    struct statvfs st;
    if (::statvfs(p.c_str(), &st) != 0) return std::nullopt;
    return disk_free_bytes(p);
}

const std::map<std::string, int64_t>& dm_per_side() {
    static const std::map<std::string, int64_t> m = {
        {"TNG50-1", 2160},  {"TNG50-2", 1080},  {"TNG50-3", 540},   {"TNG50-4", 270},  {"TNG100-1", 1820},
        {"TNG100-2", 910},  {"TNG100-3", 455},  {"TNG300-1", 2500}, {"TNG300-2", 1250}, {"TNG300-3", 625}};
    return m;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ shared facts
std::string api_key_file() { return py_path(runlog::expand_user("~") + "/.tng_api_key"); }

bool api_key_available() {
    const char* k = std::getenv("TNG_API_KEY");
    if (k && !py_strip(k).empty()) return true;
    const std::string f = api_key_file();
    return is_file(f) && ::access(f.c_str(), R_OK) == 0;
}

std::vector<std::string> tng_simulations() {
    // TNG_DM_PER_SIDE's order (the Python dict's), each with its -Dark twin first
    static const char* const order[] = {"TNG50-1",  "TNG50-2",  "TNG50-3",  "TNG50-4",  "TNG100-1",
                                        "TNG100-2", "TNG100-3", "TNG300-1", "TNG300-2", "TNG300-3"};
    std::vector<std::string> out;
    for (const char* r : order) {
        out.push_back(std::string(r) + "-Dark");
        out.push_back(r);
    }
    return out;
}

std::optional<int64_t> dm_particles(const std::string& sim) {
    std::string run = sim;
    if (run.size() >= 5 && run.compare(run.size() - 5, 5, "-Dark") == 0) run.resize(run.size() - 5);
    const auto it = dm_per_side().find(run);
    if (it == dm_per_side().end()) return std::nullopt;
    return it->second * it->second * it->second;
}

const std::vector<std::pair<int64_t, double>>& snapshot_ladder() {
    // python/dtfelib/config.py's SNAPSHOT_TO_REDSHIFT, read as data: its "'NNN': z," lines
    static const std::vector<std::pair<int64_t, double>> ladder = [] {
        std::vector<std::pair<int64_t, double>> out;
        std::ifstream f(places().repo + "/python/dtfelib/config.py");
        std::string line;
        bool in = false;
        while (std::getline(f, line)) {
            if (!in) {
                in = line.rfind("SNAPSHOT_TO_REDSHIFT = {", 0) == 0;
                continue;
            }
            if (py_strip(line).rfind("}", 0) == 0) break;
            const auto q1 = line.find('\''), q2 = q1 == std::string::npos ? q1 : line.find('\'', q1 + 1);
            const auto colon = q2 == std::string::npos ? q2 : line.find(':', q2);
            if (colon == std::string::npos) continue;
            const auto key = runlog::py_int_text(line.substr(q1 + 1, q2 - q1 - 1));
            std::string val = line.substr(colon + 1);
            if (const auto c = val.find(','); c != std::string::npos) val.resize(c);
            const auto z = runlog::py_float_text(val);
            if (key && z) out.emplace_back(*key, *z);
        }
        std::sort(out.begin(), out.end());
        return out;
    }();
    return ladder;
}

SnapshotState snapshot_state(const std::string& sim_path, int64_t n) {
    const std::string s3 = snap3(n);
    const std::string sd = join(sim_path, "snapdir_" + s3), gd = join(sim_path, "groups_" + s3);
    SnapshotState st;
    const Chunks snap = chunks_in(sd, "snap_" + s3 + ".", "NumFilesPerSnapshot");
    st.chunks = snap.there, st.of = snap.of, st.whole = snap.whole;
    st.merged = is_file(join(sd, "combined_" + s3 + ".hdf5"));
    const Chunks groups = chunks_in(gd, "fof_subhalo_tab_" + s3 + ".", "NumFiles");
    st.gc_chunks = groups.there, st.gc_of = groups.of, st.gc_whole = groups.whole;
    st.gc_merged = is_file(join(gd, "combined_fof_subhalo_tab_" + s3 + ".hdf5"));
    return st;
}

static bool dark_run(const std::string& sim) { return sim.size() >= 5 && sim.compare(sim.size() - 5, 5, "-Dark") == 0; }

std::set<std::string> tng_fields_there(const std::string& sim_path, int64_t n, bool raw_gas, bool glance) {
    const std::string s3 = snap3(n), sd = join(sim_path, "snapdir_" + s3);
    const std::vector<std::string> places = tng_column_places(sd, {join(sd, "combined_" + s3 + ".hdf5")});
    std::string files;                                    // each with its size and time: they are read again when one changed
    for (const std::string& p : places) {
        std::vector<std::string> in = {p};
        if (!glance && is_dir(p)) {
            in.clear();
            for (const auto& e : list_dir(p))
                if (e.rfind("snap_" + s3 + ".", 0) == 0) in.push_back(join(p, e));
        }
        for (const auto& f : in)
            if (const std::string s = file_stamp(f); s != "-") files += f + ' ' + s + '\n';
    }
    if (files.empty()) return {};
    static std::mutex m;
    static std::map<std::tuple<std::string, bool, bool>, std::pair<std::string, std::set<std::string>>> kept;
    const std::lock_guard<std::mutex> lock(m);
    auto& [of, there] = kept[{sd, raw_gas, glance}];
    if (of == files) return there;
    if (RememberedOnly::leaves("columns|" + sd + (raw_gas ? "|gas" : "|") + (glance ? "|glance" : "|"),
                               [=] { (void)tng_fields_there(sim_path, n, raw_gas, glance); }))
        return {};
    of = files;
    there.clear();
    for (const int type : {0, 1}) {
        std::vector<std::string> at = places;
        if (type == 0 && !raw_gas) at.pop_back();         // (the snapshot's own folder is the last)
        try {
            const TngColumns columns(type, at, s3, glance);
            // (the gas brings its positions; the dark matter's are the snapshot's particles, which may come later)
            for (const TngField& f : tng_fields())
                if (f.type == type && (type == 1 || !columns.place("Coordinates").empty()) &&
                    std::none_of(f.columns.begin(), f.columns.end(), [&](const std::string& c) { return columns.place(c).empty(); }))
                    there.insert(f.name);
        } catch (const std::exception&) {                 // (places that do not belong together: lamina tng-fields says so)
        }
    }
    return there;
}

bool all_tng_fields_there(const std::string& sim_path, const std::string& sim, int64_t n) {
    const std::vector<TngField> fields = tng_fields_for(dark_run(sim), n);
    if (fields.empty()) return false;
    const std::set<std::string> there = tng_fields_there(sim_path, n, true, true);
    return std::all_of(fields.begin(), fields.end(), [&](const TngField& f) { return there.count(f.name) > 0; });
}

SimState sim_state(const std::string& sim_path) {
    const std::string td = join(sim_path, "Merger Trees");
    SimState st;
    st.tree_chunks = count_glob(td, "tree_extended.", ".hdf5");
    st.tree_merged = is_file(join(td, "combined_tree_extended.hdf5"));
    for (const char* name : {"ics.hdf5", "snap_ics.hdf5"})
        if (const std::string f = join(sim_path, name); is_file(f)) st.ics_raw = true, st.ics_whole = st.ics_whole || !cut_short(f);
    st.ics_converted = is_file(join(sim_path, "combined_ics.hdf5"));
    return st;
}

std::vector<int64_t> data_snapshots(const std::string& sim_path) {
    std::set<int64_t> found;
    for (const auto& [n, z] : snapshot_ladder()) found.insert(n);
    for (const auto& e : list_dir(sim_path)) {
        if (e.rfind("snapdir_", 0) != 0 && e.rfind("groups_", 0) != 0) continue;
        const auto first = e.find('_');
        const auto second = e.find('_', first + 1);
        const std::string part = e.substr(first + 1, second == std::string::npos ? std::string::npos : second - first - 1);
        if (const auto n = runlog::py_int_text(part)) found.insert(*n);
    }
    return {found.begin(), found.end()};
}

// ------------------------------------------------------------------------------------------------ the Data job
DataSpec::DataSpec() {
    const char* r = ::Env::value("LAMINA_DATA_ROOT");
    data_root = r ? r : "";
}

DataSpec DataSpec::from_dict(const json::object& d) {
    DataSpec s;
    auto boolean = [&](const char* k, bool& out) {
        if (const json::value* v = d.if_contains(k)) out = truthy(*v);
    };
    if (const json::value* v = d.if_contains("data_root"); v && v->is_string()) s.data_root = std::string(v->as_string());
    if (const json::value* v = d.if_contains("sim"); v && v->is_string()) s.sim = std::string(v->as_string());
    if (const json::value* v = d.if_contains("snapshots"); v && v->is_array()) {
        s.snapshots.clear();
        for (const auto& x : v->as_array())
            if (const auto i = runlog::py_int(x)) s.snapshots.push_back(*i);
    }
    boolean("download_snapshots", s.download_snapshots);
    boolean("download_groupcats", s.download_groupcats);
    boolean("download_trees", s.download_trees);
    boolean("download_ics", s.download_ics);
    boolean("merge_snapshots", s.merge_snapshots);
    boolean("merge_groupcats", s.merge_groupcats);
    boolean("merge_trees", s.merge_trees);
    boolean("convert_ics", s.convert_ics);
    boolean("delete_chunks", s.delete_chunks);
    boolean("tng_fields", s.tng_fields);
    return s;
}

json::object DataSpec::to_dict() const {
    json::array sn;
    for (const auto n : snapshots) sn.emplace_back(n);
    return {{"data_root", data_root},
            {"sim", sim},
            {"snapshots", sn},
            {"download_snapshots", download_snapshots},
            {"download_groupcats", download_groupcats},
            {"download_trees", download_trees},
            {"download_ics", download_ics},
            {"merge_snapshots", merge_snapshots},
            {"merge_groupcats", merge_groupcats},
            {"merge_trees", merge_trees},
            {"convert_ics", convert_ics},
            {"delete_chunks", delete_chunks},
            {"tng_fields", tng_fields}};
}

// the merge of this job deletes the gas and the stars with the chunks
static bool drops_gas(const DataSpec& s) { return s.merge_snapshots && s.delete_chunks && !dark_run(s.sim); }

DataSpec::Todo DataSpec::todo() const {
    Todo t;
    const std::string sp = sim_path();
    const std::set<int64_t> uniq(snapshots.begin(), snapshots.end());
    for (const auto n : uniq) {
        t.states.emplace_back(n, snapshot_state(sp, n));
        const SnapshotState& st = t.states.back().second;
        if (!st.merged) t.snaps.push_back(n);
        if (!st.gc_merged) t.gcs.push_back(n);
        const bool chunks = download_snapshots && !st.merged && !st.whole;
        if (chunks) t.fetch_snaps.push_back(n);
        if (download_groupcats && !st.gc_merged && !st.gc_whole) t.fetch_gcs.push_back(n);
        if (!tng_fields) continue;
        // the chunks this job downloads have every column, and the merge keeps the dark matter's
        const bool gas_goes = drops_gas(*this) && !st.merged;
        std::vector<TngField> fields = tng_fields_for(dark_run(sim), n);
        if (chunks) std::erase_if(fields, [&](const TngField& f) { return f.type == 1 || !gas_goes; });
        if (fields.empty()) continue;
        const std::set<std::string> there = tng_fields_there(sp, n, !gas_goes);
        if (std::any_of(fields.begin(), fields.end(), [&](const TngField& f) { return !there.count(f.name); })) t.fetch_fields.push_back(n);
    }
    t.whole = sim_state(sp);
    t.trees = !t.whole.tree_merged;
    t.ics = !t.whole.ics_converted;
    t.fetch_trees = download_trees && t.trees;
    t.fetch_ics = download_ics && t.ics && !t.whole.ics_whole;
    return t;
}

std::vector<Step> DataSpec::steps() const {
    const Todo t = todo();
    const auto numbers = [](const std::vector<int64_t>& v) {
        std::vector<std::string> out;
        for (const auto n : v) out.push_back(std::to_string(n));
        return out;
    };
    const std::vector<std::string> snaps = numbers(t.snaps), gcs = numbers(t.gcs);
    const std::vector<std::string> fetch_snaps = numbers(t.fetch_snaps), fetch_gcs = numbers(t.fetch_gcs), fetch_fields = numbers(t.fetch_fields);
    Env env;
    env.set("LAMINA_DATA_ROOT", data_root);
    env.set("PYTHON", analysis_python());
    const std::string dl = places().repo + "/scripts/download_snapshots.sh";
    std::vector<Step> out;
    std::map<std::string, std::string> have;     // what a download step fetches -> its label
    auto add_download = [&](const std::string& what, const std::string& which, std::vector<std::string> argv, const std::string& after = "") {
        out.push_back(Step{"download " + what + which, std::move(argv), env, "", after});
        have.emplace(what, out.back().label);
    };
    auto with = [](std::vector<std::string> a, const std::vector<std::string>& more) {
        a.insert(a.end(), more.begin(), more.end());
        return a;
    };
    if (!fetch_snaps.empty()) add_download("snapshots", " " + joined(fetch_snaps, " "), with({dl, "-s", sim}, fetch_snaps));
    if (!fetch_gcs.empty()) add_download("group catalogues", " " + joined(fetch_gcs, " "), with({dl, "-c", "-s", sim}, fetch_gcs));
    if (t.fetch_trees) add_download("merger trees", "", {dl, "-t", "-s", sim});
    if (t.fetch_ics) add_download("initial conditions", "", {dl, "-i", "-s", sim});
    // (a merge that deletes the gas waits for its columns too, so they wait for the chunks; the last download: the merge
    // is the next step, and the copied commands say so with '&&')
    if (!fetch_fields.empty())
        add_download("TNG's own fields", " " + joined(fetch_fields, " "), with({dl, "--tng-fields", "-s", sim}, fetch_fields),
                     drops_gas(*this) && have.count("snapshots") ? have["snapshots"] : "");
    const std::vector<std::string> merge = {places().repo + "/lamina", "merge", "-d", sim_path()};
    const std::vector<std::string> tail = delete_chunks ? std::vector<std::string>{"--delete-chunks"}
                                                        : std::vector<std::string>{};
    std::vector<std::string> snap_tail = tail;                  // (the gas and stars go too: problems() says so)
    if (drops_gas(*this)) snap_tail.push_back("--drop-other-types");
    auto after = [&](const char* k) {
        const auto it = have.find(k);
        return it == have.end() ? std::string() : it->second;
    };
    if (merge_snapshots && !snaps.empty())
        out.push_back(Step{"merge snapshots " + joined(snaps, " "), with(with(with(merge, {"--snaps"}), snaps), snap_tail),
                           Env{}, "", after(drops_gas(*this) && have.count("TNG's own fields") ? "TNG's own fields" : "snapshots")});
    if (merge_groupcats && !gcs.empty())
        out.push_back(Step{"merge group catalogues " + joined(gcs, " "),
                           with(with(with(merge, {"--groupcats", "--snaps"}), gcs), tail), Env{}, "", after("group catalogues")});
    if (merge_trees && t.trees)
        out.push_back(Step{"merge merger trees", with(with(merge, {"--trees"}), tail), Env{}, "", after("merger trees")});
    if (convert_ics && t.ics)
        out.push_back(Step{"merge initial conditions", with(with(merge, {"--ics"}), tail), Env{}, "", after("initial conditions")});
    return out;
}

std::vector<std::string> DataSpec::stale_partials() const {
    const Todo t = todo();
    const std::string sp = sim_path();
    std::vector<std::string> cands, out;
    if (merge_snapshots)
        for (const auto n : t.snaps) cands.push_back(join(sp, "snapdir_" + snap3(n) + "/combined_" + snap3(n) + ".hdf5.partial"));
    if (merge_groupcats)
        for (const auto n : t.gcs)
            cands.push_back(join(sp, "groups_" + snap3(n) + "/combined_fof_subhalo_tab_" + snap3(n) + ".hdf5.partial"));
    if (merge_trees && t.trees) cands.push_back(join(sp, "Merger Trees/combined_tree_extended.hdf5.partial"));
    if (convert_ics && t.ics) cands.push_back(join(sp, "combined_ics.hdf5.partial"));
    for (const auto& c : cands)
        if (is_file(c)) out.push_back(c);
    return out;
}

std::pair<int64_t, int64_t> DataSpec::download_bytes() const {
    const int64_t n_part = dm_particles(sim).value_or(0);
    int64_t raw = 0, merged = 0;
    const std::set<int64_t> uniq(snapshots.begin(), snapshots.end());
    for (const auto n : uniq) {
        const SnapshotState st = snapshot_state(sim_path(), n);
        if (download_snapshots && !st.merged && !st.chunks) raw += n_part * kRawBytesPerParticle;
        else if (download_snapshots && !st.merged && st.of > st.chunks) raw += int64_t(double(n_part) * kRawBytesPerParticle * double(st.of - st.chunks) / double(st.of));
        if (merge_snapshots && !st.merged) merged += n_part * kMergedBytesPerParticle;
    }
    if (const SimState st = download_ics || convert_ics ? sim_state(sim_path()) : SimState{}; !st.ics_converted) {
        if (download_ics && !st.ics_whole) raw += n_part * kIcsBytesPerParticle;
        if (convert_ics) merged += n_part * kIcsBytesPerParticle;
    }
    for (const auto n : tng_fields ? todo().fetch_fields : std::vector<int64_t>{}) {
        const bool full = tng_full_snapshot(n);
        const int64_t bytes = (dark_run(sim) ? 0 : kGasColumnBytes + (full ? kMagneticColumnBytes : 0)) + (full ? kDmColumnBytes : 0);
        const Chunks c = chunks_in(join(sim_path(), "snapdir_" + snap3(n) + "/columns"), "snap_" + snap3(n) + ".", "NumFilesPerSnapshot");
        raw += int64_t(double(n_part * bytes) * (c.of ? double(std::max<int64_t>(0, c.of - c.there)) / double(c.of) : 1.));
    }
    return {raw, merged};
}

Problems DataSpec::problems() const {
    Problems out = root_problems(data_root);
    if (!out.empty()) return out;
    if (sim.empty()) return {{"hint", "Name the simulation to download"}};
    bool name_ok = true;
    for (unsigned char c : sim)
        name_ok = name_ok && (std::isalnum(c) || c == '_' || c == '.' || c == '+' || c == '-') && c < 0x80;
    if (!name_ok) return {{"error", "Not a simulation name: " + sim}};
    const bool per_snap = download_snapshots || download_groupcats || merge_snapshots || merge_groupcats || tng_fields;
    const bool whole = download_trees || download_ics || merge_trees || convert_ics;
    if (!(per_snap || whole)) return {{"hint", "Tick what to get"}};
    if (per_snap && snapshots.empty() && !whole) return {{"hint", "Tick the snapshots to get"}};
    const Todo t = todo();
    const bool dark = dark_run(sim);
    std::vector<std::string> none, few, had, alone;               // TNG's own fields: not in this snapshot, not all of them, there, without particles
    if (tng_fields)
        for (const auto& [n, st] : t.states) {
            const auto in = [n = n](const std::vector<int64_t>& v) { return std::find(v.begin(), v.end(), n) != v.end(); };
            if (tng_fields_for(dark, n).empty()) {
                none.push_back(snap3(n));
                continue;
            }
            if (!tng_full_snapshot(n)) few.push_back(snap3(n));
            if (!in(t.fetch_fields) && !in(t.fetch_snaps)) had.push_back(snap3(n));
            if (!st.merged && !st.chunks && !download_snapshots) alone.push_back(snap3(n));
        }
    const std::string no_fields = none.empty() ? "" : "Mini snapshot " + joined(none, " ") + ": none of TNG's own fields";
    if (steps().empty()) return {{"error", none.empty() ? "Everything ticked is there already" : no_fields}};
    if (per_snap && snapshots.empty()) {
        std::vector<std::string> once;
        if ((download_trees || merge_trees) && t.trees) once.push_back("merger trees");
        if ((download_ics || convert_ics) && t.ics) once.push_back("initial conditions");
        out.emplace_back("warning", "No snapshot ticked: only the " + joined(once, " and "));
    }
    const auto sims = tng_simulations();
    if (t.fetches() && sim.rfind("Quijote-", 0) == 0) {
        out.emplace_back("error", "Quijote boxes come through Globus: use Quijote box… under Other simulations");
    } else if (t.fetches()) {
        if (std::find(sims.begin(), sims.end(), sim) == sims.end())
            out.emplace_back("warning", sim + " is not a TNG run: the download may fail");
        if (!api_key_available())
            out.emplace_back("error", "No TNG API key: enter it in Settings");
        if (which("wget").empty()) out.emplace_back("error", "Downloads need wget: install it");
        if (!dark && !t.fetch_snaps.empty())
            out.emplace_back("warning", "Downloads the gas and stars too, but merges only the dark matter");
    }
    std::vector<std::string> skipped;
    if (download_snapshots || merge_snapshots)
        for (const auto& [n, st] : t.states)
            if (st.merged) skipped.push_back("snapshot " + snap3(n));
    if (download_groupcats || merge_groupcats)
        for (const auto& [n, st] : t.states)
            if (st.gc_merged) skipped.push_back("groups " + snap3(n));
    if ((download_trees || merge_trees) && !t.trees) skipped.push_back("merger trees");
    if ((download_ics || convert_ics) && !t.ics) skipped.push_back("initial conditions");
    if (!skipped.empty())
        out.emplace_back("warning", "Already merged, left out: " + joined(skipped, ", "));
    if (!had.empty()) out.emplace_back("warning", "Already there, left out: TNG's own fields " + joined(had, " "));
    if (!none.empty()) out.emplace_back("warning", no_fields);
    if (!few.empty()) out.emplace_back("warning", "Mini snapshot " + joined(few, " ") + ": no TNG potential, dispersion or magnetic field");
    if (!alone.empty()) out.emplace_back("warning", "No particles for snapshot " + joined(alone, " ") + ": TNG's own fields need them too");
    auto state_of = [&](int64_t n) {
        for (const auto& [m, st] : t.states)
            if (m == n) return st;
        return SnapshotState{};
    };
    if (merge_snapshots && !download_snapshots) {
        std::vector<std::string> empty;
        for (const auto n : t.snaps)
            if (!state_of(n).chunks) empty.push_back(snap3(n));
        if (!empty.empty()) out.emplace_back("warning", "No chunks to merge for snapshot " + joined(empty, " "));
    }
    if (merge_groupcats && !download_groupcats) {
        std::vector<std::string> empty;
        for (const auto n : t.gcs)
            if (!state_of(n).gc_chunks) empty.push_back(snap3(n));
        if (!empty.empty()) out.emplace_back("warning", "No group catalogue chunks to merge for " + joined(empty, " "));
    }
    if (delete_chunks)
        out.emplace_back("warning", dark ? "Deleting the chunks loses the double-precision positions"
                                         : "Deleting the chunks loses the gas, the stars and the double-precision positions");
    const auto [raw, merged] = download_bytes();
    const auto stale = stale_partials();
    if (!stale.empty()) {
        double b = 0;
        for (const auto& p : stale) b += double(file_size(p));
        out.emplace_back("warning", "A stopped merge left " + gb::disk(b) + ": the merge removes it first");
    }
    std::optional<double> free = disk_free(data_root);
    if (free)
        for (const auto& p : stale) *free += double(file_size(p));
    const double need = double(raw + merged);
    if (free && need > *free)
        out.emplace_back("error", "Not enough disk: ~" + gb::disk(need) + " needed, " + gb::disk(*free) + " free");
    else if (free && need > 0.8 * *free)
        out.emplace_back("warning", "~" + gb::disk(need) + " needed, " + gb::disk(*free) + " free");
    return out;
}

std::string DataSpec::summary() const {
    std::vector<std::string> parts;
    if (download_snapshots || download_groupcats || download_trees || download_ics || tng_fields) parts.push_back("download");
    if (merge_snapshots || merge_groupcats || merge_trees || convert_ics) parts.push_back("merge");
    const std::string sep = " \xC2\xB7 ";
    return "Data" + sep + sim + sep + snaps_text(snapshots) + sep + (parts.empty() ? "nothing" : joined(parts, " + "));
}

}  // namespace lamina::jobs
