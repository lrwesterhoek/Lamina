// What is on disk for the run tabs (jobs.h, runspec.py's discovery helpers): the simulations under a data root, a
// simulation's merged snapshots and its image planes, and the natural order of simulation names.
#include "../posix_compat.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <filesystem>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <set>

#include "jobs.h"
#include "jobs_detail.h"
#include "util.h"
#include "../env_knobs.h"

namespace lamina::jobs {

using namespace detail;

namespace {

// a directory's entries; with hidden = false, as a glob pattern that does not start with '.' sees them
std::vector<std::string> entries(const std::string& d, bool hidden) {
    std::vector<std::string> out;
    DIR* dir = ::opendir(d.c_str());
    if (!dir) return out;
    while (dirent* e = ::readdir(dir)) {
        const std::string n = e->d_name;
        if (n == "." || n == "..") continue;
        if (!hidden && n[0] == '.') continue;
        out.push_back(n);
    }
    ::closedir(dir);
    return out;
}

bool starts(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }
bool ends(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// a 'combined_NNN.hdf5' name: its number (three digits), else -1
int64_t combined_number(const std::string& n) {
    if (n.size() != 17 || !starts(n, "combined_") || !ends(n, ".hdf5")) return -1;
    for (size_t k = 9; k < 12; k++)
        if (!std::isdigit(static_cast<unsigned char>(n[k]))) return -1;
    return std::stoll(n.substr(9, 3));
}

}  // namespace

std::vector<std::string> simulations(const std::string& root) {
    if (!root_ok(root)) return {};
    const std::string r = expanded(root);
    if (!is_dir(r)) return {};
    std::vector<std::string> dirs;
    for (const auto& e : entries(r, true)) dirs.push_back(join(r, e));
    for (const auto& e : entries(r, true)) {
        const std::string f = join(r, e);
        if (is_dir(f))
            for (const auto& c : entries(f, true)) dirs.push_back(join(f, c));
    }
    std::set<std::string> names;
    for (const auto& d : dirs) {
        if (!is_dir(d)) continue;
        bool any = false;
        for (const auto& s : entries(d, false)) {
            if (!starts(s, "snapdir_") || !is_dir(join(d, s))) continue;
            for (const auto& c : entries(join(d, s), false))
                if (starts(c, "combined_") && ends(c, ".hdf5")) any = true;
            if (any) break;
        }
        if (any) names.insert(name_of(d));
    }
    return {names.begin(), names.end()};
}

std::vector<SnapInfo> snapshots(const std::string& sim_path, const std::function<bool(const std::string&)>& done,
                                const std::string& prefix, const std::string& estimator) {
    std::vector<std::pair<std::string, std::string>> files;     // (snapdir, combined file), in path order
    for (const auto& s : entries(sim_path, false)) {
        if (!starts(s, "snapdir_")) continue;
        const std::string sd = join(sim_path, s);
        if (!is_dir(sd)) continue;
        for (const auto& c : entries(sd, false))
            if (combined_number(c) >= 0) files.emplace_back(s, c);
    }
    std::sort(files.begin(), files.end());
    std::vector<SnapInfo> out;
    for (const auto& [s, c] : files) {
        const std::string sd = join(sim_path, s);
        SnapInfo i;
        i.n = combined_number(c);
        i.z = hdf5_redshift(join(sd, c));
        i.done = done ? done(sd) : has_outputs(sd, prefix, estimator);
        out.push_back(i);
    }
    std::stable_sort(out.begin(), out.end(), [](const SnapInfo& a, const SnapInfo& b) { return a.n < b.n; });
    return out;
}

std::vector<std::string> planes(const std::string& sim_path) {
    std::vector<std::string> out;
    for (const auto& e : entries(sim_path, false))
        if (e.find("plane") != std::string::npos && ends(e, ".bin") && e.find("plane") + 5 <= e.size() - 4 &&
            is_file(join(sim_path, e)))
            out.push_back(join(sim_path, e));
    std::sort(out.begin(), out.end());
    return out;
}

bool sim_less(const std::string& a, const std::string& b) {
    // grids.sim_sort_key: the name split at its digit runs, the runs compared as numbers, the rest case-blind
    auto parts = [](const std::string& s) {
        std::vector<std::string> p{""};
        bool digit = false;
        for (char ch : s) {
            const bool d = std::isdigit(static_cast<unsigned char>(ch));
            if (d != digit) {
                p.emplace_back();
                digit = d;
            }
            p.back().push_back(d ? ch : char(std::tolower(static_cast<unsigned char>(ch))));
        }
        return p;
    };
    auto num_cmp = [](std::string x, std::string y) {
        x.erase(0, std::min(x.find_first_not_of('0'), x.size()));
        y.erase(0, std::min(y.find_first_not_of('0'), y.size()));
        if (x.size() != y.size()) return x.size() < y.size() ? -1 : 1;
        return x.compare(y) < 0 ? -1 : x.compare(y) > 0 ? 1 : 0;
    };
    const auto pa = parts(a), pb = parts(b);
    for (size_t i = 0; i < std::min(pa.size(), pb.size()); i++) {
        const int c = i % 2 ? num_cmp(pa[i], pb[i]) : (pa[i] < pb[i] ? -1 : pa[i] > pb[i] ? 1 : 0);
        if (c) return c < 0;
    }
    return pa.size() < pb.size();
}

std::string analysis_cache_dir() {
    if (const char* e = ::Env::value("LAMINA_ANALYSIS_CACHE"); e && *e) return detail::expanded(e);
    const char* xdg = std::getenv("XDG_CONFIG_HOME");
    const std::string base = xdg && *xdg ? std::string(xdg) : std::string("~/.config");
    // ~/.config/lamina/cache_dir, else the Python launcher's ~/.config/dtfe/cache_dir (config.py read_setting_file)
    const std::string cfg = detail::expanded(base), fresh = cfg + "/lamina/cache_dir", old = cfg + "/dtfe/cache_dir";
    std::error_code ec;
    std::ifstream in(!std::filesystem::exists(fresh, ec) && std::filesystem::exists(old, ec) ? old : fresh);
    std::string line;
    if (in && std::getline(in, line)) {
        const auto a = line.find_first_not_of(" \t\r"), b = line.find_last_not_of(" \t\r");
        line = a == std::string::npos ? "" : line.substr(a, b - a + 1);
        if (!line.empty()) {
            const std::string d = detail::expanded(line);
            if (lamina_is_abs(d)) return d;
        }
    }
    return places().repo + "/python/cache";
}

std::string void_cache_dir() { return (std::filesystem::path(cache_root()) / "voids").generic_string(); }
std::string lamina_cache_dir() { return cache_root(); }

std::vector<std::pair<std::string, double>> figures(const std::vector<std::string>& roots, std::optional<double> since,
                                                    size_t limit) {
    namespace fs = std::filesystem;
    std::map<std::string, double> found;
    for (const auto& root : roots) {
        std::error_code ec;
        if (!fs::is_directory(root, ec)) continue;
        // os.walk follows no symlinked folders; a file's link is resolved
        for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
             it != end; it.increment(ec)) {
            if (ec) break;
            std::error_code fe;
            if (it->is_directory(fe)) continue;
            std::string name = it->path().filename().generic_string();
            for (auto& c : name) c = char(std::tolower(static_cast<unsigned char>(c)));
            bool image = false;
            for (const char* sfx : {".png", ".pdf", ".jpg", ".jpeg", ".svg"}) {
                const size_t n = std::strlen(sfx);
                image = image || (name.size() >= n && name.compare(name.size() - n, n, sfx) == 0);
            }
            if (!image) continue;
            struct stat st {};
            if (::stat(it->path().generic_string().c_str(), &st) != 0) continue;
#ifdef __APPLE__
            const double mt = double(st.st_mtimespec.tv_sec) + double(st.st_mtimespec.tv_nsec) * 1e-9;
#else
            const double mt = double(st.st_mtim.tv_sec) + double(st.st_mtim.tv_nsec) * 1e-9;
#endif
            if (since && mt < *since) continue;
            const std::string real = fs::weakly_canonical(it->path(), fe).generic_string();
            found[real.empty() ? it->path().generic_string() : real] = mt;
        }
    }
    std::vector<std::pair<std::string, double>> out(found.begin(), found.end());
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    if (out.size() > limit) out.resize(limit);
    return out;
}

}  // namespace lamina::jobs
