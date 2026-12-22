#include "tess_cache.h"

#include <algorithm>
#include <cmath>
#include <tuple>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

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

std::string cache_match_key(const std::string& desc) {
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
// kept by a precision filter: any (want 0), or a descriptor of that float size or none
bool real_kept(const std::string& desc, int want) {
    const int r = descriptor_real(desc);
    return want == 0 || r == 0 || r == want;
}
}  // namespace

std::optional<std::array<int, 3>> cached_split(const std::string& cache, const std::string& combined, const std::string& ics,
                                               int real_bytes) {
    std::error_code ec0;
    const std::string d = expand_home(cache);
    if (!fs::is_directory(d, ec0)) return std::nullopt;
    std::vector<std::string> names;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(d, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (starts_with(n, "tess_") && ends_with(n, ".tess")) names.push_back(n);
    }
    std::sort(names.begin(), names.end());
    const std::string want_input = canonical_path(combined) + " " + cache_file_stamp(combined);
    const std::string want_lag = ics.empty() ? "" : canonical_path(ics) + " ";
    std::vector<std::pair<std::array<int, 3>, int>> sets;      // in order of first appearance
    std::set<std::string> seen;                                  // the partitions counted (cache_match_key)
    for (const auto& n : names) {
        std::ifstream in((fs::path(d) / n).generic_string(), std::ios::binary);
        char magic[8];
        if (!in.read(magic, 8) || std::memcmp(magic, "DTFETESS", 8) != 0) continue;
        uint32_t len = 0;
        if (!in.read(reinterpret_cast<char*>(&len), 4) || !(len > 0 && len < (1u << 20))) continue;
        std::string desc(len, '\0');
        if (!in.read(desc.data(), len)) continue;
        char marker[8];
        if (!in.read(marker, 8) || std::memcmp(marker, "DTFECHK1", 8) != 0) continue;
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

// a flat mesh's: '<DTFEFLAT><uint32 format 1 or 2><uint32 n><n bytes>' (2: double Eulerian positions, 17 Dec)
std::optional<std::string> read_flat_descriptor(std::ifstream& in) {
    char m[8];
    if (!in.read(m, 8) || std::memcmp(m, "DTFEFLAT", 8) != 0) return std::nullopt;
    uint32_t fmt = 0, len = 0;
    if (!in.read(reinterpret_cast<char*>(&fmt), 4) || !in.read(reinterpret_cast<char*>(&len), 4)) return std::nullopt;
    if ((fmt != 1 && fmt != 2) || !(len > 0 && len < (1u << 20))) return std::nullopt;
    std::string desc(len, '\0');
    if (!in.read(desc.data(), len)) return std::nullopt;
    return desc;
}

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

bool periodic_of(const std::map<std::string, std::string>& fl) {
    auto it = fl.find("periodic");
    return strip(it == fl.end() ? std::string("1") : it->second) == "1";
}

std::string field(const std::map<std::string, std::string>& fl, const char* k) {
    auto it = fl.find(k);
    return it == fl.end() ? std::string() : it->second;
}

}  // namespace

double machine_ram_bytes() {
    const long pages = ::sysconf(_SC_PHYS_PAGES), size = ::sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || size <= 0) return 16.0 * double(1ull << 30);
    return physical_memory_bytes();   // (or a batch job's or container's smaller limit)
}

std::optional<ServerCost> server_cost(const std::string& snapshot, bool phase_space, double ram_bytes) {
    int64_t n = 0;
    try {
        h5::quiet();
        h5::Id f = h5::open_file(snapshot);
        h5::Id hd = h5::open_group(f, "Header");
        const char* key = h5::has_attr(hd, "NumPart_Total") ? "NumPart_Total" : "NumPart_ThisFile";
        for (int64_t v : h5::attr_ints(hd, key)) n += v;
    } catch (...) {
        return std::nullopt;
    }
    const double ram = ram_bytes > 0 ? ram_bytes : machine_ram_bytes();
    const double budget = 0.6 * ram;
    const double per_vertex = (phase_space ? 658.0 : 640.0) + 160.0;
    constexpr double kStandardPadding = 15.0;            // dtfelib.estimator.STANDARD_PADDING
    const double copies = phase_space ? kWholeCopies
                                      : std::pow(1.0 + 2.0 * kStandardPadding / std::cbrt(double(std::max<int64_t>(n, 1))), 3.0);
    const double single = double(n) * copies * per_vertex + double(n) * 64.0;
    ServerCost c;
    c.particles = n;
    c.split = single > budget;
    c.single_gb = single / 1e9;
    c.budget_gb = budget / 1e9;
    const double on_disk = double(n) * (c.split ? kSplitCopies : kWholeCopies);
    c.cache_gb = on_disk * kTessBytesPerVertex / 1e9;
    c.flat_gb = on_disk * kFlatBytesPerVertex / 1e9;
    return c;
}

double split_copies(int64_t particles, const std::array<int, 3>& part, double lag_pad) {
    const double side = std::cbrt(double(std::max<int64_t>(particles, 1)));
    double c = 1;
    for (int p : part) c *= 1.0 + 2.0 * lag_pad * double(std::max(p, 1)) / side;
    return c;
}

std::map<std::vector<int>, std::vector<CachedPartition>> cached_partition_sets(const std::string& cache,
                                                                              const std::string& snapshot,
                                                                              const std::string& lagrangian,
                                                                              std::optional<bool> periodic,
                                                                              int real_bytes) {
    std::map<std::vector<int>, std::vector<CachedPartition>> sets;
    std::set<std::string> seen;                                  // the partitions listed (cache_match_key)
    if (cache.empty()) return sets;
    const std::string d = expand_home(cache);
    std::error_code ec;
    if (!fs::is_directory(d, ec)) return sets;
    const std::string want_input = canonical_path(snapshot) + " " + cache_file_stamp(snapshot);
    const std::string want_lag = lagrangian.empty() ? "" : canonical_path(lagrangian) + " ";
    for (const auto& tess : sorted_names(d, ".tess")) {
        std::ifstream in(tess, std::ios::binary);
        const auto desc = read_descriptor(in, "DTFETESS");
        if (!desc) continue;
        char marker[8];
        if (!in.read(marker, 8) || std::memcmp(marker, "DTFECHK1", 8) != 0) continue;
        const auto fl = descriptor_fields(*desc);
        if ((field(fl, "format") != "3" && field(fl, "format") != "4") || field(fl, "input") != want_input) continue;
        if (rebuilt_format(*desc)) continue;
        if (!want_lag.empty() && !starts_with(field(fl, "lagrange"), want_lag)) continue;
        const bool per = periodic_of(fl);
        if (periodic && per != *periodic) continue;
        std::string on;
        std::vector<int> nums;
        if (!partition_numbers(field(fl, "partition"), on, nums)) continue;
        if (on != "1" || (nums.size() != 2 && nums.size() != 3)) continue;
        if (!real_kept(*desc, real_bytes) || !seen.insert(cache_match_key(*desc)).second) continue;   // (a twin: once)
        CachedPartition p;
        p.tess = tess;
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
        const std::string occ = tess + ".occ";
        p.occ = fs::is_regular_file(occ, ec) ? occ : "";
        p.bytes = uint64_t(fs::file_size(tess, ec));
        p.periodic = per;
        sets[nums].push_back(p);
    }
    return sets;
}

TessState tessellation_state(const std::string& cache, const std::string& snapshot, const std::string& lagrangian,
                             std::optional<bool> periodic, bool phase_space) {
    TessState none;
    if (cache.empty() || snapshot.empty()) return none;
    const std::string d = expand_home(cache);
    std::error_code ec;
    if (!fs::is_directory(d, ec)) return none;
    const std::string want_input = canonical_path(snapshot) + " " + cache_file_stamp(snapshot);
    const std::string want_lag = lagrangian.empty() ? "" : canonical_path(lagrangian) + " ";
    struct Rec {
        uint64_t tess = 0, flat = 0;
    };
    // split (empty: one whole tessellation) -> descriptor -> sizes; splits in order of first appearance
    std::vector<std::pair<std::vector<int>, std::map<std::string, Rec>>> by_split;
    auto paths = sorted_names(d, ".tess");
    for (const auto& p : sorted_names(d, ".tess.flat")) paths.push_back(p);
    for (const auto& path : paths) {
        const bool flat = ends_with(path, ".flat");
        std::ifstream in(path, std::ios::binary);
        std::optional<std::string> desc;
        if (flat) {
            desc = read_flat_descriptor(in);
        } else {
            desc = read_descriptor(in, "DTFETESS");
            char marker[8];
            if (desc && (!in.read(marker, 8) || std::memcmp(marker, "DTFECHK1", 8) != 0)) desc.reset();
        }
        if (!desc) continue;
        const uint64_t size = uint64_t(fs::file_size(path, ec));
        if (ec) continue;
        const auto fl = descriptor_fields(*desc);
        if ((field(fl, "format") != "3" && field(fl, "format") != "4") || field(fl, "input") != want_input) continue;
        if (rebuilt_format(*desc)) continue;
        if (!want_lag.empty() && !starts_with(field(fl, "lagrange"), want_lag)) continue;
        if (periodic && periodic_of(fl) != *periodic) continue;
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
        Rec& r = it->second[cache_match_key(*desc)];      // (twins of one partition: one)
        (flat ? r.flat : r.tess) += size;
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
                                       bool ids) {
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
        bool input = false, lag = false, id = false;
        std::string line;
        for (int i = 0; i < 64 && std::getline(in, line) && line != "end"; i++) {   // the text header
            input = input || line == want_input;
            lag = lag || line == want_lag;
            id = id || starts_with(line, want_ids);
        }
        if (input && lag && id && line == "end") {
            const auto bytes = fs::file_size(e.path(), ec);
            if (!ec) return uint64_t(bytes);
        }
    }
    return std::nullopt;
}

std::optional<Occupancy> read_occupancy(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in || !read_descriptor(in, "DTFEOCC1")) return std::nullopt;
    uint32_t n = 0;
    uint64_t nvert = 0, words = 0;
    if (!in.read(reinterpret_cast<char*>(&n), 4) || !in.read(reinterpret_cast<char*>(&nvert), 8) ||
        !in.read(reinterpret_cast<char*>(&words), 8))
        return std::nullopt;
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
