#include "tess_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <tuple>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

#include "../env_knobs.h"
#include "../posix_compat.h"

#include "h5util.h"
#include "util.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {
std::string expand_home(const std::string& p) {
    if (!p.empty() && p[0] == '~') {
        const char* h = std::getenv("HOME");
        return std::string(h ? h : "") + p.substr(1);
    }
    return p;
}
}  // namespace

std::vector<std::string> kept_tessellation_folders(const std::string& dir) {
    const std::string mine = dir + "/.lamina-tessellation-cache", old = dir + "/.dtfe-tessellation-cache";
    std::error_code ec;
    if (!fs::is_directory(old, ec)) return {mine};
    if (!fs::is_directory(mine, ec)) return {old};
    return {mine, old};
}
std::string tessellation_folder(const std::string& dir) { return kept_tessellation_folders(dir).front(); }

std::string cache_match_key(const std::string& desc0) {
    std::string desc = desc0;
    if (const size_t w = desc.find("\npartition=0 "); w != std::string::npos && desc.find("\nbuild=PS") != std::string::npos)
        desc.erase(w + 13, desc.find_first_not_of("0123456789,", w + 13) - (w + 13));
    if (desc.find("\nlagPadding=") == std::string::npos) return desc;
    const size_t p = desc.find("\npadding=");
    if (p == std::string::npos) return desc;
    const size_t e = desc.find('\n', p + 1);
    return desc.substr(0, p) + (e == std::string::npos ? std::string() : desc.substr(e));
}

namespace {
// the descriptor's 'real=' (the build's float size, on its 'dim=' line), 0 when it has none
int descriptor_real(const std::string& desc) {
    const size_t p = desc.find(" real=");
    if (p == std::string::npos) return 0;
    return std::atoi(desc.c_str() + p + 6);
}
// a descriptor the binaries build again instead of reading (cache_key_lines.h cacheMatchKey): a PS-DTFE format 3 from a
// single-precision build (its Eulerian positions rounded to float); a double build's format 3 is a twin of format 4
bool rebuilt_format(const std::string& desc) {
    return desc.compare(0, 9, "format=3\n") == 0 && desc.find("\nbuild=PS") != std::string::npos &&
           descriptor_real(desc) == 4;
}
// the paddings the programs take by themselves, in mean particle spacings (user_options.cc; the query client's '--padding'
// for the standard one)
constexpr double kPSPadding = 5.0, kStandardPadding = 15.0, kLagPadding = 8.0;
// kept by a precision filter: any (want 0), or a descriptor of that float size or none
bool real_kept(const std::string& desc, int want) {
    const int r = descriptor_real(desc);
    return want == 0 || r == 0 || r == want;
}

// '<magic><uint32 n><n bytes>' (grids._read_descriptor); nullopt when not one
std::optional<std::string> read_descriptor(std::ifstream& in, const char* magic) {
    char m[8];
    if (!in.read(m, 8) || std::memcmp(m, magic, 8) != 0) return std::nullopt;
    uint32_t len = 0;
    if (!in.read(reinterpret_cast<char*>(&len), 4) || !(len > 0 && len < (1u << 20))) return std::nullopt;
    std::string desc(len, '\0');
    if (!in.read(desc.data(), len)) return std::nullopt;
    return desc;
}

// a flat mesh's: '<DTFEFLAT><uint32 format><uint32 n><n bytes>' (ps_flat_mesh.h; 1: single Eulerian positions, 2: double,
// 3: with what an exact zoom's deposit needs besides); its format in 'format'
std::optional<std::string> read_flat_descriptor(std::ifstream& in, uint32_t& format) {
    char m[8];
    if (!in.read(m, 8) || std::memcmp(m, "DTFEFLAT", 8) != 0) return std::nullopt;
    uint32_t len = 0;
    if (!in.read(reinterpret_cast<char*>(&format), 4) || !in.read(reinterpret_cast<char*>(&len), 4)) return std::nullopt;
    if (format < 1 || format > 3 || !(len > 0 && len < (1u << 20))) return std::nullopt;
    std::string desc(len, '\0');
    if (!in.read(desc.data(), len)) return std::nullopt;
    return desc;
}

// a format 3 flat mesh's header after its descriptor (FlatHeader, KEEP IN STEP): its tessellation's vertices, and where its
// occupancy map lies
constexpr int kFlatSections = 13, kFlatOcc = 10;
struct FlatLayout {
    uint32_t dim, real, vel, scal;
    uint64_t vertices, cells;
    int32_t nb[3];
    uint32_t pad;
    uint64_t all_vertices;
    double mass_bound, alpha;
    uint64_t flat_tets, off[kFlatSections], len[kFlatSections];
};
std::optional<FlatLayout> read_flat_layout(std::ifstream& in) {
    const auto at = in.tellg();
    if (at < 0) return std::nullopt;
    FlatLayout h;
    in.seekg((int64_t(at) + 7) / 8 * 8);
    if (!in.read(reinterpret_cast<char*>(&h), sizeof h)) return std::nullopt;
    return h;
}

std::vector<std::string> sorted_names(const std::string& d, const std::string& suffix) {
    std::vector<std::string> names;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(d, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (starts_with(n, "tess_") && ends_with(n, suffix)) names.push_back((fs::path(d) / n).generic_string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

// A file of a run with '--scalar-dataset' or other data blocks than the usual, which are part of its identity: Explore's
// server, its exact zooms and the stacks read no particle value and the usual blocks, so they never load it.
bool other_blocks(const std::string& desc) {
    return desc.find("\nscalarDataset=") != std::string::npos || desc.find("\nblocks=") != std::string::npos;
}

// A folder's tessellations and compact copies with their descriptors, read once for as long as the folder does not change (a
// folder that many snapshots share is asked at every step in Explore). One changed a moment ago is read again: some disks
// keep the time to two seconds.
struct TessFile {
    std::string path, desc;
    uint64_t bytes = 0;
    bool flat = false;
    // an exact run can take a partition from it: a tessellation, or a flat mesh of format 3 (all that a run of PS-DTFE
    // '--flat-mesh' leaves)
    bool exact = true;
};
std::shared_ptr<const std::vector<TessFile>> tess_files(const std::string& d) {
    struct Read {
        long long when = 0;
        std::shared_ptr<const std::vector<TessFile>> files;
    };
    static std::mutex m;
    static std::map<std::string, Read> known;
    std::error_code ec;
    const auto t = fs::last_write_time(d, ec);
    const bool settled = !ec && fs::file_time_type::clock::now() - t > std::chrono::seconds(4);
    const long long when = ec ? 0 : static_cast<long long>(t.time_since_epoch().count());
    if (settled) {
        const std::lock_guard<std::mutex> l(m);
        if (const auto it = known.find(d); it != known.end() && it->second.when == when) return it->second.files;
    }
    auto files = std::make_shared<std::vector<TessFile>>();
    for (const bool flat : {false, true})
        for (const auto& path : sorted_names(d, flat ? ".tess.flat" : ".tess")) {
            std::ifstream in(path, std::ios::binary);
            char marker[8];
            uint32_t format = 0;
            auto desc = flat ? read_flat_descriptor(in, format) : read_descriptor(in, "DTFETESS");
            if (!desc || other_blocks(*desc) || (!flat && (!in.read(marker, 8) || std::memcmp(marker, "DTFECHK1", 8) != 0)))
                continue;
            const uint64_t bytes = uint64_t(fs::file_size(path, ec));
            if (!ec) files->push_back({path, std::move(*desc), bytes, flat, !flat || format == 3});
        }
    if (settled) {
        const std::lock_guard<std::mutex> l(m);
        known[d] = {when, files};
    }
    return files;
}
}  // namespace

std::optional<std::array<int, 3>> cached_split(const std::string& cache, const std::string& combined, const std::string& ics,
                                               int real_bytes) {
    std::error_code ec0;
    const std::string d = expand_home(cache);
    if (!fs::is_directory(d, ec0)) return std::nullopt;
    const std::string want_input = canonical_path(combined) + " " + cache_file_stamp(combined);
    const std::string want_lag = ics.empty() ? "" : canonical_path(ics) + " ";
    std::vector<std::pair<std::array<int, 3>, int>> sets;      // in order of first appearance
    std::set<std::string> seen;                                  // the partitions counted (cache_match_key)
    const auto files = tess_files(d);
    for (const auto& file : *files) {
        if (!file.exact) continue;
        const std::string& desc = file.desc;
        std::map<std::string, std::string> fl;
        std::istringstream ss(desc);
        std::string line;
        while (std::getline(ss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t eq = line.find('=');
            const std::string key = line.substr(0, eq);
            const std::string val = eq == std::string::npos ? "" : line.substr(eq + 1);
            if (!key.empty() && !fl.count(key)) fl[key] = val;
        }
        if ((fl["format"] != "3" && fl["format"] != "4") || fl["input"] != want_input) continue;
        if (rebuilt_format(desc)) continue;
        if (!want_lag.empty() && !starts_with(fl["lagrange"], want_lag)) continue;
        std::string per = fl.count("periodic") ? fl["periodic"] : "1";
        per.erase(0, per.find_first_not_of(" \t\n"));
        per.erase(per.find_last_not_of(" \t\n") + 1);
        if (per != "1") continue;
        const std::string part = fl["partition"];
        const size_t sp = part.find(' ');
        if (sp == std::string::npos) continue;
        const std::string on = part.substr(0, sp);
        std::string triple = part.substr(sp + 1);
        triple = triple.substr(0, triple.find(' '));
        while (!triple.empty() && triple.front() == ',') triple.erase(0, 1);
        while (!triple.empty() && triple.back() == ',') triple.pop_back();
        std::vector<int> nums;
        bool bad = false;
        std::stringstream ts(triple);
        std::string tok;
        while (std::getline(ts, tok, ',')) {
            if (tok.empty()) continue;
            try {
                size_t used = 0;
                nums.push_back(std::stoi(tok, &used));
                if (used != tok.size()) bad = true;
            } catch (...) {
                bad = true;
            }
        }
        if (bad || on != "1" || nums.size() != 3) continue;
        if (!real_kept(desc, real_bytes) || !seen.insert(cache_match_key(desc)).second) continue;   // (a twin: once)
        const std::array<int, 3> t{nums[0], nums[1], nums[2]};
        auto it = std::find_if(sets.begin(), sets.end(), [&](const auto& s) { return s.first == t; });
        if (it == sets.end()) sets.push_back({t, 1});
        else it->second++;
    }
    if (sets.empty()) return std::nullopt;
    // max over (share of the split cached, partitions cached); the first such set wins a tie
    size_t best = 0;
    auto key = [&](size_t i) {
        const auto& t = sets[i].first;
        return std::make_pair(double(sets[i].second) / double(int64_t(t[0]) * t[1] * t[2]), sets[i].second);
    };
    for (size_t i = 1; i < sets.size(); i++)
        if (key(i) > key(best)) best = i;
    return sets[best].first;
}

namespace {

std::map<std::string, std::string> descriptor_fields(const std::string& desc) {
    std::map<std::string, std::string> fl;
    std::istringstream ss(desc);
    std::string line;
    while (std::getline(ss, line)) {
        const size_t eq = line.find('=');
        const std::string key = line.substr(0, eq);
        const std::string val = eq == std::string::npos ? "" : line.substr(eq + 1);
        if (!key.empty() && !fl.count(key)) fl[key] = val;
    }
    return fl;
}

std::string strip(std::string v, const char* chars = " \t\n\r\f\v") {
    v.erase(0, v.find_first_not_of(chars));
    const size_t e = v.find_last_not_of(chars);
    v.erase(e == std::string::npos ? 0 : e + 1);
    return v;
}

// 'on rest...' of the partition line: (on, the numbers of its first word, ok)
bool partition_numbers(const std::string& part, std::string& on, std::vector<int>& nums) {
    const size_t sp = part.find(' ');
    if (sp == std::string::npos) return false;
    on = part.substr(0, sp);
    std::string triple = part.substr(sp + 1);
    triple = triple.substr(0, triple.find(' '));
    triple = strip(triple, ",");
    nums.clear();
    std::stringstream ts(triple);
    std::string tok;
    while (std::getline(ts, tok, ',')) {
        if (tok.empty()) continue;
        try {
            size_t used = 0;
            const std::string t = strip(tok);
            nums.push_back(std::stoi(t, &used));
            if (used != t.size()) return false;
        } catch (...) {
            return false;
        }
    }
    return true;
}

bool periodic_of(const std::map<std::string, std::string>& fl) {
    auto it = fl.find("periodic");
    return strip(it == fl.end() ? std::string("1") : it->second) == "1";
}

std::string field(const std::map<std::string, std::string>& fl, const char* k) {
    auto it = fl.find(k);
    return it == fl.end() ? std::string() : it->second;
}

}  // namespace

std::optional<int64_t> snapshot_particles(const std::string& snapshot) {
    const auto n = remembered_value(snapshot, "all particles", [snapshot]() -> std::optional<double> {
        h5::quiet();
        h5::Id f;
        try {
            f = h5::open_file(snapshot);
        } catch (const std::exception&) {
            throw Unread{};                              // (it cannot be read now: nothing is remembered)
        }
        try {
            h5::Id hd = h5::open_group(f, "Header");
            const char* key = h5::has_attr(hd, "NumPart_Total") ? "NumPart_Total" : "NumPart_ThisFile";
            int64_t all = 0;
            for (int64_t v : h5::attr_ints(hd, key)) all += v;
            return double(all);
        } catch (...) {
            return std::nullopt;
        }
    });
    return n ? std::optional<int64_t>(int64_t(*n)) : std::nullopt;
}

std::optional<ServerCost> server_cost(const std::string& snapshot, bool phase_space, double ram_bytes) {
    const auto particles = snapshot_particles(snapshot);
    if (!particles) return std::nullopt;
    const int64_t n = *particles;
    const double budget = memory_budget::automatic(ram_bytes > 0 ? ram_bytes : physical_memory_bytes(),
                                                   ram_bytes > 0 ? -1.0 : available_memory_bytes());
    const double per_vertex = (phase_space ? memory_budget::kPSVertexBytes : memory_budget::kStdVertexBytes) +
                              memory_budget::kParallelBuildBytes;
    const double copies = phase_space ? kWholeCopies
                                      : std::pow(1.0 + 2.0 * kStandardPadding / std::cbrt(double(std::max<int64_t>(n, 1))), 3.0);
    const double single = double(n) * copies * per_vertex + double(n) * (phase_space ? 72.0 : 36.0);   // (sizeof Particle_data)
    ServerCost c;
    c.particles = n;
    c.split = single > budget;
    c.single_gb = single / gb::kMemory;
    c.budget_gb = budget / gb::kMemory;
    const double on_disk = double(n) * (c.split ? kSplitCopies : kWholeCopies);
    c.cache_gb = on_disk * kTessBytesPerVertex / 1e9;
    c.flat_gb = on_disk * kFlatBytesPerVertex / 1e9;
    return c;
}

bool compact_alone(bool phase_space, bool periodic, int dim) {
    return phase_space && periodic && dim == 3 && ::Env::tristate("LAMINA_FLAT_PARTITION") != 0;
}

double split_copies(int64_t particles, const std::array<int, 3>& part, double lag_pad) {
    const double side = std::cbrt(double(std::max<int64_t>(particles, 1)));
    double c = 1;
    for (int p : part) c *= 1.0 + 2.0 * lag_pad * double(std::max(p, 1)) / side;
    return c;
}

namespace {

using Fields = std::map<std::string, std::string>;
// which of a folder's tessellations count: of this input file, and its descriptor and that one's lines
struct Kept {
    std::string input;
    std::function<bool(const std::string&, const Fields&)> rest;
    // its lines when it counts
    std::optional<Fields> operator()(const std::string& desc) const {
        if (desc.find("\ninput=" + input + "\n") == std::string::npos || rebuilt_format(desc)) return std::nullopt;
        auto fl = descriptor_fields(desc);
        if ((field(fl, "format") != "3" && field(fl, "format") != "4") || !rest(desc, fl)) return std::nullopt;
        return fl;
    }
};
std::string input_key(const std::string& snapshot) { return canonical_path(snapshot) + " " + cache_file_stamp(snapshot); }

// those of a snapshot (with these initial conditions; '' = any), whatever else their runs were
Kept of_snapshot(const std::string& snapshot, const std::string& lagrangian, std::optional<bool> periodic, int real_bytes) {
    const std::string want_lag = lagrangian.empty() ? "" : canonical_path(lagrangian) + " ";
    return {input_key(snapshot), [=](const std::string& desc, const Fields& fl) {
                return (want_lag.empty() || starts_with(field(fl, "lagrange"), want_lag)) &&
                       (!periodic || periodic_of(fl) == *periodic) && real_kept(desc, real_bytes);
            }};
}

std::map<std::vector<int>, std::vector<CachedPartition>> partition_sets(const std::string& cache, const Kept& kept) {
    std::map<std::vector<int>, std::vector<CachedPartition>> sets;
    std::set<std::string> seen;                                  // the partitions listed (cache_match_key)
    if (cache.empty()) return sets;
    const std::string d = expand_home(cache);
    std::error_code ec;
    if (!fs::is_directory(d, ec)) return sets;
    const auto files = tess_files(d);
    for (const auto& file : *files) {
        const auto lines = file.exact ? kept(file.desc) : std::nullopt;
        if (!lines) continue;
        const Fields& fl = *lines;
        std::string on;
        std::vector<int> nums;
        if (!partition_numbers(field(fl, "partition"), on, nums)) continue;
        if (on != "1" || (nums.size() != 2 && nums.size() != 3)) continue;
        if (!seen.insert(cache_match_key(file.desc)).second) continue;   // (a twin: once)
        CachedPartition p;
        p.tess = file.path;
        p.flat = file.flat;
        const std::string reg = field(fl, "region");
        const size_t sp = reg.find(' ');
        if (sp != std::string::npos) {
            std::stringstream rs(strip(reg.substr(sp + 1), ","));
            std::string tok;
            try {
                while (std::getline(rs, tok, ',')) p.region.push_back(std::stod(tok));
            } catch (...) {
                p.region.clear();
            }
        }
        // (a flat mesh holds its map itself)
        const std::string occ = file.flat ? file.path : file.path + ".occ";
        p.occ = fs::is_regular_file(occ, ec) ? occ : "";
        p.bytes = file.bytes;
        p.periodic = periodic_of(fl);
        sets[nums].push_back(p);
    }
    return sets;
}

}  // namespace

std::map<std::vector<int>, std::vector<CachedPartition>> cached_partition_sets(const std::string& cache,
                                                                              const std::string& snapshot,
                                                                              const std::string& lagrangian,
                                                                              std::optional<bool> periodic,
                                                                              int real_bytes) {
    return partition_sets(cache, of_snapshot(snapshot, lagrangian, periodic, real_bytes));
}

namespace {

// 'x,x,...' of a descriptor line against the numbers wanted, as it writes them (single precision, six digits); 'wider':
// larger ones too
bool numbers_match(const std::string& line, const std::vector<double>& want, bool wider = false) {
    std::stringstream in(line);
    std::string tok;
    size_t n = 0;
    while (std::getline(in, tok, ',')) {
        if (strip(tok).empty()) continue;
        const double v = std::atof(tok.c_str());
        if (n >= want.size() || !((wider && v > want[n]) || std::fabs(v - want[n]) <= 1e-5 * std::fabs(want[n]))) return false;
        n++;
    }
    return n == want.size();
}

// What a phase-space run reads of a snapshot and its box: the particles of type 1, of every type in a zoom simulation's
// (user_options.cc applyZoomInput), and the header's box in the file's unit; no particles when it cannot tell
struct Contents {
    double particles = 0;
    std::vector<double> box;
    bool zoom = false;
};
int zoom_types(const std::string& path) {
    int types = 0;
    try {
        h5::Id f = h5::open_file(path);
        for (int t = 0; t < 6 && h5::exists(f, "Zoom"); t++)
            if (h5::exists(f, "PartType" + std::to_string(t))) types |= 1 << t;
    } catch (...) {
    }
    return types;
}
Contents contents_of(const std::string& snapshot, const std::string& lagrangian) {
    static std::mutex m;
    static std::map<std::string, Contents> known;
    const std::string key = snapshot + "|" + cache_file_stamp(snapshot) + "|" + lagrangian + "|" + cache_file_stamp(lagrangian);
    const std::lock_guard<std::mutex> l(m);
    if (const auto it = known.find(key); it != known.end()) return it->second;
    if (RememberedOnly::leaves("contents|" + key, [=] { (void)contents_of(snapshot, lagrangian); })) return {};
    Contents c;
    try {
        h5::quiet();
        int types = zoom_types(snapshot);
        if (!types) types = zoom_types(lagrangian);
        c.zoom = types != 0;
        h5::Id f = h5::open_file(snapshot);
        h5::Id hd = h5::open_group(f, "Header");
        const auto n = h5::attr_ints(hd, h5::has_attr(hd, "NumPart_Total") ? "NumPart_Total" : "NumPart_ThisFile");
        for (size_t t = 0; t < n.size(); t++)
            if (t == 1 || (types >> t & 1)) c.particles += double(n[t]);
        const std::vector<double> size = h5::attr_doubles(hd, "BoxSize");
        for (size_t a = 0; a < 6 && !size.empty(); a++) c.box.push_back(a % 2 ? size[a / 2 < size.size() ? a / 2 : 0] : 0.0);
    } catch (...) {
        c.particles = 0;
    }
    if (known.size() > 500) known.clear();
    return known[key] = c;
}

// Is a tessellation the one 'run' would load? Every line of its key (tessellation_cache.h makeDescriptor, KEEP IN STEP) but
// the split itself is what the run's arguments give
Kept of_run(const TessRun& run) {
    const std::string want_lag = run.lagrangian.empty() ? std::string(" absent")
                                                        : canonical_path(run.lagrangian) + " " + cache_file_stamp(run.lagrangian);
    const auto in_file = std::make_shared<std::optional<Contents>>();     // (the snapshot read once, when one gets that far)
    const auto rest = [=](const std::string& desc, const Fields& fl) {
        const auto is = [&](const char* key, const std::string& value) { return field(fl, key) == value; };
        const std::string part = field(fl, "partition");
        const bool whole = starts_with(part, "0 ");
        if (!starts_with(field(fl, "dim"), std::to_string(run.dim) + " ") ||
            !real_kept(desc, run.real_bytes) || !starts_with(field(fl, "build"), run.phase_space ? "PS" : "std") ||
            (run.phase_space ? !is("lagrange", want_lag) : is("paddingTest", "0") == run.periodic) || periodic_of(fl) != run.periodic ||
            !starts_with(field(fl, "region"), "00 ") || !is("randomSample", "-1") || !is("poisson", "0") ||
            !starts_with(field(fl, "redshiftSpace"), "0 ") || (whole && !ends_with(part, " partNo=-1")) ||
            (whole && run.phase_space && !ends_with(field(fl, "lagRegion"), " subgrid=0 deferNorm=0")))
            return false;
        if (!*in_file) *in_file = contents_of(run.snapshot, run.lagrangian);
        const Contents& c = **in_file;
        if (c.particles > 0 && !is("type", std::to_string(run.input_type))) return false;
        std::vector<double> box = run.box.empty() ? c.box : run.box;
        if (box.size() < size_t(2 * run.dim) || !(run.mpc_unit > 0)) return !(c.particles > 0);   // (not a file it can read)
        box.resize(size_t(2 * run.dim));
        for (double& v : box) v /= run.mpc_unit;
        if (!numbers_match(field(fl, "MpcUnit"), {run.mpc_unit}) || !numbers_match(field(fl, "box"), box)) return false;
        // the padding: a zoom simulation's may be wider than the program's own (user_options.cc applyZoomInput)
        if (fl.count("lagPadding")) return numbers_match(field(fl, "lagPadding"), {kLagPadding}, c.zoom);
        if (!(c.particles > 0)) return true;
        std::vector<double> pad;
        for (size_t a = 0; a < box.size(); a++)
            pad.push_back((run.phase_space ? kPSPadding : kStandardPadding) / std::pow(c.particles, 1.0 / run.dim) *
                          (box[a / 2 * 2 + 1] - box[a / 2 * 2]));
        return numbers_match(field(fl, "padding"), pad, c.zoom);
    };
    return {input_key(run.snapshot), rest};
}

}  // namespace

std::map<std::vector<int>, std::vector<CachedPartition>> cached_partition_sets(const std::string& cache, const TessRun& run) {
    return partition_sets(cache, of_run(run));
}

uint64_t cached_whole(const std::string& cache, const TessRun& run) {
    const std::string d = expand_home(cache);
    std::error_code ec;
    if (cache.empty() || !fs::is_directory(d, ec)) return 0;
    const Kept kept = of_run(run);
    uint64_t best = 0;
    const auto files = tess_files(d);
    for (const auto& file : *files)
        if (const auto fl = file.flat ? std::nullopt : kept(file.desc); fl && starts_with(field(*fl, "partition"), "0 "))
            best = std::max(best, file.bytes);
    return best;
}

namespace {

TessState state_of(const std::string& cache, bool phase_space, const Kept& kept) {
    TessState none;
    if (cache.empty()) return none;
    const std::string d = expand_home(cache);
    std::error_code ec;
    if (!fs::is_directory(d, ec)) return none;
    struct Rec {
        uint64_t tess = 0, flat = 0;
    };
    // split (empty: one whole tessellation) -> descriptor -> sizes; splits in order of first appearance
    std::vector<std::pair<std::vector<int>, std::map<std::string, Rec>>> by_split;
    const auto files = tess_files(d);
    for (const auto& file : *files) {
        const auto lines = kept(file.desc);
        if (!lines) continue;
        const Fields& fl = *lines;
        std::string on;
        std::vector<int> nums;
        const std::string part = fl.count("partition") ? field(fl, "partition") : std::string("0 ");
        if (!partition_numbers(part, on, nums)) continue;
        const bool keyed = on == "1" && (nums.size() == 2 || nums.size() == 3);
        if (on == "1" && !keyed) continue;
        const std::vector<int> key = keyed ? nums : std::vector<int>{};
        auto it = std::find_if(by_split.begin(), by_split.end(), [&](const auto& e) { return e.first == key; });
        if (it == by_split.end()) {
            by_split.push_back({key, {}});
            it = by_split.end() - 1;
        }
        Rec& r = it->second[cache_match_key(file.desc)];      // (twins of one partition: one)
        (file.flat ? r.flat : r.tess) += file.bytes;
    }
    std::optional<std::pair<std::tuple<bool, bool, double, bool>, TessState>> best;
    for (const auto& [split, parts] : by_split) {
        int64_t n = 1;
        for (int v : split) n *= v;
        TessState st;
        st.split = split;
        st.parts = n;
        st.built = std::min<int64_t>(n, int64_t(parts.size()));
        int64_t fl = 0;
        for (const auto& [k, r] : parts) {
            if (r.flat) fl++;
            st.bytes += r.tess + r.flat;
        }
        st.flat = std::min(n, fl);
        st.complete = st.built == n;
        st.ready = st.built == n && (split.empty() || !phase_space || st.flat == n);
        const auto rank = std::make_tuple(st.ready, st.complete, double(st.built) / double(n), !split.empty());
        if (!best || rank > best->first) best = std::make_pair(rank, st);
    }
    return best ? best->second : none;
}

}  // namespace

TessState tessellation_state(const std::string& cache, const std::string& snapshot, const std::string& lagrangian,
                             std::optional<bool> periodic, bool phase_space) {
    return snapshot.empty() ? TessState() : state_of(cache, phase_space, of_snapshot(snapshot, lagrangian, periodic, 0));
}

TessState tessellation_state(const std::string& cache, const TessRun& run) {
    return run.snapshot.empty() ? TessState() : state_of(cache, run.phase_space, of_run(run));
}

bool globals_recorded(const std::string& cache, const std::string& snapshot, const std::string& lagrangian) {
    if (cache.empty()) return false;
    const std::string d = expand_home(cache);
    std::error_code ec;
    if (!fs::is_directory(d, ec)) return false;
    const std::string want_input = "input=" + canonical_path(snapshot) + " " + cache_file_stamp(snapshot);
    const std::string want_lag =
        lagrangian.empty() ? "" : "lagrange=" + canonical_path(lagrangian) + " " + cache_file_stamp(lagrangian);
    for (const auto& e : fs::directory_iterator(d, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (!starts_with(n, "globals_") || !ends_with(n, ".txt")) continue;
        std::ifstream in(e.path());
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(in, line)) lines.push_back(line);
        auto has = [&](const std::string& s) { return std::find(lines.begin(), lines.end(), s) != lines.end(); };
        if (has(want_input) && (want_lag.empty() || has(want_lag)) && has("end")) return true;
    }
    return false;
}

std::optional<uint64_t> lattice_cached(const std::string& cache, const std::string& snapshot, const std::string& lagrangian,
                                       bool ids, double smooth_sites, bool starts_as_given) {
    if (cache.empty()) return std::nullopt;
    const std::string d = expand_home(cache);
    std::error_code ec;
    if (!fs::is_directory(d, ec)) return std::nullopt;
    const std::string want_input = "input=" + canonical_path(snapshot) + " " + cache_file_stamp(snapshot);
    const std::string want_lag = "lagrange=" + (lagrangian.empty() ? std::string(" absent")
                                                                   : canonical_path(lagrangian) + " " + cache_file_stamp(lagrangian));
    const std::string want_ids = ids ? "ids=1 " : "ids=0 ";
    for (const auto& e : fs::directory_iterator(d, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (!starts_with(n, "lattice_") || !ends_with(n, ".bin")) continue;
        std::ifstream in(e.path(), std::ios::binary);
        bool input = false, lag = false, id = false, given = false;
        double sites = 0;
        std::string line;
        for (int i = 0; i < 64 && std::getline(in, line) && line != "end"; i++) {   // the text header
            input = input || line == want_input;
            lag = lag || line == want_lag;
            id = id || starts_with(line, want_ids);
            if (starts_with(line, "smooth=1 sites=")) {
                sites = std::strtod(line.c_str() + 15, nullptr);
                given = ends_with(line, " start=0");
            }
        }
        if (input && lag && id && sites == smooth_sites && given == starts_as_given && line == "end") {
            const auto bytes = fs::file_size(e.path(), ec);
            if (!ec) return uint64_t(bytes);
        }
    }
    return std::nullopt;
}

std::optional<Occupancy> read_occupancy(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    uint32_t n = 0;
    uint64_t nvert = 0, words = 0;
    if (ends_with(path, ".flat")) {
        uint32_t format = 0;
        if (!in || !read_flat_descriptor(in, format) || format != 3) return std::nullopt;
        const auto h = read_flat_layout(in);
        if (!h || !in.seekg(int64_t(h->off[kFlatOcc]))) return std::nullopt;
        n = uint32_t(kOccN), nvert = h->vertices, words = h->len[kFlatOcc] / 8;
    } else if (!in || !read_descriptor(in, "DTFEOCC1") || !in.read(reinterpret_cast<char*>(&n), 4) ||
               !in.read(reinterpret_cast<char*>(&nvert), 8) || !in.read(reinterpret_cast<char*>(&words), 8)) {
        return std::nullopt;
    }
    constexpr uint64_t kWords = uint64_t(kOccN) * kOccN * kOccN / 64;
    if (n != uint32_t(kOccN) || (words != 0 && words != kWords)) return std::nullopt;
    Occupancy o;
    o.vertices = nvert;
    o.bits.assign(size_t(kWords) * 64, false);
    if (words == 0) return o;
    std::vector<uint64_t> raw(words);
    if (!in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(words * 8))) return std::nullopt;
    for (uint64_t w = 0; w < words; w++)
        for (int b = 0; b < 64; b++) o.bits[size_t(w * 64 + uint64_t(b))] = (raw[w] >> b) & 1u;   // little bit order
    return o;
}

bool occupancy_touches(const std::vector<bool>& bits, const std::vector<double>& region, bool periodic,
                       const std::array<std::array<double, 2>, 3>& window) {
    std::array<std::vector<int>, 3> idx;
    for (int d = 0; d < 3; d++) {
        const double lo = region[size_t(2 * d)], length = region[size_t(2 * d + 1)] - region[size_t(2 * d)];
        const double w = kOccN / length;
        int b0 = int(std::floor((window[size_t(d)][0] - lo) * w)) - 1;
        int b1 = int(std::floor((window[size_t(d)][1] - lo) * w)) + 1;
        if (periodic) {
            if (b1 - b0 + 1 >= kOccN) b0 = 0, b1 = kOccN - 1;
            for (int b = b0; b <= b1; b++) idx[size_t(d)].push_back(((b % kOccN) + kOccN) % kOccN);
        } else {
            const int a = std::max(0, std::min(b0, kOccN - 1)), z = std::max(0, std::min(b1, kOccN - 1));
            for (int b = a; b <= z; b++) idx[size_t(d)].push_back(b);
        }
    }
    for (int i : idx[0])
        for (int j : idx[1])
            for (int k : idx[2])
                if (bits[size_t((i * kOccN + j) * kOccN + k)]) return true;
    return false;
}

}  // namespace lamina
