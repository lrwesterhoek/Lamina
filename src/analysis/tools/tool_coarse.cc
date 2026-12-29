// lamina coarse: the coarse copies of a 3D output's grids, for Lamina's Explore (it shows a z-plane from a small
// copy at once while the full plane is read, and its 3D view averages a copy instead of the whole grid).
//
// For each level L (default 512 256) below the grid's N that divides it, every grid file '<prefix>.<suffix>' gets a
// copy '<dir>/coarse<L>/<prefix>.<suffix>' at L^3, then the level's record in the output's '<prefix>.manifest.json'
// (section "coarse"), which vouches for each copy while its full grid is unchanged (coarse_files in fieldset.cc).
// A copy is, over each block of (N/L)^3 cells:
//   mean  the mean (the cell averages a run writes: density, velocity, the face gradient: exact at L^3)
//   or    a bitwise OR (the bitmasks and flags)
//   mass  the velocity dispersion over the block's mass: sum_i rho_i (sigma_i^2 + (v_i - V)(v_i - V)) / sum_i rho_i,
//         V the block's density-weighted velocity (the trace and the tensor; 'mass-den' without a velocity grid)
//   gas-mass  the gas's temperature and metallicity over the block's gas: sum_i g_i T_i / sum_i g_i, g the gas's density
//   mass-vel  the velocity: the block's momentum over its mass, sum_i rho_i v_i / sum_i rho_i (the mean where it holds
//         no mass); a copy weighted by other grids names them in its stamp record ('deps') and goes stale with them
// One pass over each file makes every level. The full grids are only read.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

#include "../base/cli.h"
#include "../base/copy_kernels.h"
#include "../../posix_compat.h"
#include <cerrno>
#include <fcntl.h>

#include "../grids/fieldset.h"
#include "tools.h"
#include "../base/util.h"
#include "../../gb_units.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

constexpr int64_t kSlabBytes = int64_t(256) << 20;
const char* const kNoGrid[] = {".json", ".runlog", ".partial", ".lock", ".tmp", ".failed", ".txt", ".log", ".csv", ".png", ".hdf5"};

struct Shape {
    int64_t n = 0;
    int item = 0;
};

Shape density_shape(const std::string& root) {
    for (const char* sfx : {"a_den", "den"}) {
        const std::string p = root + "." + sfx;
        if (!fs::is_regular_file(p)) continue;
        const int64_t size = file_stamp(p).size;
        for (int item : {4, 8}) {
            const int64_t n = int64_t(std::llround(std::cbrt(double(size) / item)));
            if (n > 0 && n * n * n * item == size) return {n, item};
        }
        return {};
    }
    return {};
}

// Reads x-layers of a grid file of n^2 x ncomp values per layer, in file order
struct LayerFile {
    int fd = -1;
    std::string path;
    int64_t n, ncomp;
    int item;
    int64_t at = 0;                             // the next layer's offset
    LayerFile(const std::string& p, int64_t n_, int64_t nc, int it) : path(p), n(n_), ncomp(nc), item(it) {
        fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open " + p);
    }
    ~LayerFile() {
        if (fd >= 0) ::close(fd);
    }
    LayerFile(const LayerFile&) = delete;
    LayerFile& operator=(const LayerFile&) = delete;
    int64_t layer() const { return n * n * ncomp * item; }
    // the next k layers' bytes (the file is read in order), in 4 parts side by side (a fast disk's speed)
    void read(int64_t k, std::vector<unsigned char>& raw) {
        const int64_t count = k * layer();
        raw.resize(size_t(count));
        const int64_t part = std::max<int64_t>(int64_t(16) << 20, (count + 3) / 4);
        std::vector<std::future<bool>> parts;
        for (int64_t p0 = 0; p0 < count; p0 += part)
            parts.push_back(std::async(std::launch::async, [this, &raw, p0, len = std::min(part, count - p0)] {
                int64_t got = 0;
                while (got < len) {
                    const ssize_t r = ::pread(fd, raw.data() + p0 + got, size_t(std::min<int64_t>(len - got, int64_t(1) << 30)),
                                              off_t(at + p0 + got));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) return false;
                    got += r;
                }
                return true;
            }));
        bool ok = true;
        for (auto& f : parts) ok = f.get() && ok;
        if (!ok)
            throw std::runtime_error(path + ": shorter than " + std::to_string(n) + "^3 x " + std::to_string(ncomp));
        at += count;
    }
};

// A copy in the making
struct Level {
    int lv;
    FILE* out;
    std::string path;
};

// One pass over the full grid 'src' writing the copy of each level (the finest first, each a divisor of the one before). The sums are
// copy_kernels.cc's; the next slab is read while this one is summed.
void coarsen_file(const std::string& root, const std::string& sfx, const std::string& src, const std::vector<Level>& levels,
                  int64_t n, int item, int64_t ncomp, const std::string& mode) {
    CoarseRule rule{mode, n, ncomp, item, {}};
    for (const Level& L : levels) rule.levels.push_back(L.lv);
    const int64_t f = rule.planes();
    LayerFile main(src, n, ncomp, item);
    const std::string pass = starts_with(sfx, "a_") ? "a_" : "";
    std::unique_ptr<LayerFile> den, vel;
    if (rule.needs_density()) den = std::make_unique<LayerFile>(root + "." + pass + (mode == "gas-mass" ? "gasDen" : "den"), n, 1, item);
    if (rule.needs_velocity()) vel = std::make_unique<LayerFile>(root + "." + pass + "vel", n, 3, item);
    // a slab: kSlabBytes of this file and the density and velocity read beside it (two slabs in memory)
    const int64_t layer = main.layer() + (den ? den->layer() : 0) + (vel ? vel->layer() : 0);
    const int64_t step = std::max<int64_t>(f, (kSlabBytes / layer) / f * f);
    struct Raw {
        std::vector<unsigned char> a, d, v;
    };
    Raw cur, ahead;
    auto read_slab = [&](int64_t s, Raw& r) {
        const int64_t k = std::min(step, n - s);
        main.read(k, r.a);
        if (den) den->read(k, r.d);
        if (vel) vel->read(k, r.v);
    };
    read_slab(0, cur);
    std::vector<std::vector<unsigned char>> out(levels.size());
    for (int64_t s = 0; s < n; s += step) {
        const int64_t groups = std::min(step, n - s) / f, blocks = rule.row_blocks();
        std::future<void> next;
        if (s + step < n) next = std::async(std::launch::async, [&, s] { read_slab(s + step, ahead); });
        for (size_t li = 0; li < levels.size(); li++) out[li].resize(size_t(groups * rule.layers(li)) * rule.layer_bytes(li));
#pragma omp parallel for collapse(2) schedule(static)
        for (int64_t g = 0; g < groups; g++)
            for (int64_t b = 0; b < blocks; b++) {
                std::vector<const void*> a(size_t(f), nullptr), d(size_t(f), nullptr), v(size_t(f), nullptr);
                for (int64_t p = 0; p < f; p++) {
                    a[size_t(p)] = cur.a.data() + (g * f + p) * main.layer();
                    if (den) d[size_t(p)] = cur.d.data() + (g * f + p) * den->layer();
                    if (vel) v[size_t(p)] = cur.v.data() + (g * f + p) * vel->layer();
                }
                std::vector<void*> to(levels.size());
                for (size_t li = 0; li < levels.size(); li++)
                    to[li] = out[li].data() + size_t(g * rule.layers(li)) * rule.layer_bytes(li);
                coarse_rows(rule, b, b + 1, a.data(), den ? d.data() : nullptr, vel ? v.data() : nullptr, to.data());
            }
        for (size_t li = 0; li < levels.size(); li++)
            if (std::fwrite(out[li].data(), 1, out[li].size(), levels[li].out) != out[li].size())
                throw std::runtime_error("cannot write " + levels[li].path);
        if (next.valid()) next.get();           // (a read error is this slab's)
        std::swap(cur, ahead);
    }
}

std::string levels_text(const std::vector<int>& lv) {
    std::string s;
    for (size_t i = 0; i < lv.size(); i++) s += (i ? ", " : "") + std::to_string(lv[i]) + "^3";
    return s;
}

// What there is to do for an output
struct Work {
    Shape sh;                                   // (n 0: no 3D density grid)
    std::vector<int> levels;                    // those asked for that divide it
    std::map<std::string, std::string> grids;   // sfx -> path (sorted)
    // per level, the copies to write: those its stamp does not vouch for under today's rules (all with --force)
    std::map<int, std::vector<std::string>> todo;
    std::map<int, json::object> keep;           // the records of the copies that stay
};

Work work_of(const std::string& root, const std::vector<int>& levels_in, bool force) {
    Work w;
    w.sh = density_shape(root);
    const int64_t n = w.sh.n;
    if (!n) return w;
    for (int lv : levels_in)
        if (lv > 0 && lv < n && n % lv == 0) w.levels.push_back(lv);
    if (w.levels.empty()) return w;
    for (const auto& sfx : coarse_grid_suffixes()) {
        const std::string p = root + "." + sfx;
        bool bad = false;
        for (const char* e : kNoGrid) bad = bad || ends_with(p, e);
        if (bad || !fs::is_regular_file(p)) continue;
        const int64_t size = file_stamp(p).size;
        if (size > 0 && size % (n * n * n * w.sh.item) == 0) w.grids[sfx] = p;
    }
    for (int lv : w.levels) {
        const auto have = coarse_files(root, lv);
        const std::optional<json::object> stamp = coarse_record(root, lv);
        for (const auto& [sfx, p] : w.grids) {
            const bool vouched = !force && have.count(sfx) && stamp &&
                                 stamp->at("files").as_object().contains(sfx) &&
                                 json_str(stamp->at("files").as_object().at(sfx).as_object().at("mode")) ==
                                     copy_mode(root, sfx);
            if (vouched) w.keep[lv][sfx] = stamp->at("files").as_object().at(sfx);
            else w.todo[lv].push_back(sfx);
        }
        if (w.todo[lv].empty()) w.todo.erase(lv);
    }
    return w;
}

std::string write_output(const std::string& root_in, const std::vector<int>& levels_in, bool force) {
    std::string root = root_in;
    while (root.size() > 1 && root.back() == '/') root.pop_back();
    Work work = work_of(root, levels_in, force);
    const Shape& sh = work.sh;
    if (!sh.n) return root + ": no 3D density grid: nothing to do";
    const int64_t n = sh.n;
    const std::vector<int>& levels = work.levels;
    if (levels.empty()) return root + ": a " + std::to_string(n) + "^3 grid: no coarser level of --levels divides it";
    auto& grids = work.grids;
    auto& todo = work.todo;
    auto& keep = work.keep;
    // a level's record: the copies in the full grids' order
    auto write_record = [&](int lv, const json::object& copies) {
        json::object s, files;
        s["prefix"] = fs::path(root).filename().generic_string();
        s["level"] = lv;
        s["n"] = n;
        s["itemsize"] = sh.item;
        for (const auto& [sfx, p] : grids)
            if (copies.contains(sfx)) files[sfx] = copies.at(sfx);
        s["files"] = files;
        write_coarse_record(root, lv, s);
    };
    for (int lv : levels)                       // (all there, by a run's own stamp: the manifest takes it over)
        if (!todo.count(lv) && fs::is_regular_file(coarse_own_stamp_path(root, lv))) write_record(lv, keep[lv]);
    if (todo.empty()) return root + ": up to date (" + levels_text(levels) + ")";
    double need = 0;
    for (const auto& [lv, sfxs] : todo)
        for (const auto& sfx : sfxs) need += double(file_stamp(grids[sfx]).size) * std::pow(double(lv) / double(n), 3);
    const std::string parent = fs::path(root).parent_path().generic_string();
    if (disk_free_bytes(parent.empty() ? "." : parent) < need + 1e9) {
        throw std::runtime_error(root + ": " + parent + " needs " + gb::disk(need) + " free");
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& [lv, sfxs] : todo) {
        fs::create_directories(coarse_dir(root, lv));
        // nothing old stays trusted while this writes; a stop costs none of the others
        if (const auto kept = keep.find(lv); kept != keep.end()) write_record(lv, kept->second);
        else clear_coarse_record(root, lv);
    }
    std::map<int, json::object> stamps = keep;
    std::set<std::string> all_sfx;
    for (const auto& [lv, sfxs] : todo) all_sfx.insert(sfxs.begin(), sfxs.end());
    const std::vector<std::vector<int>> chains = coarse_chains(levels);
    int written = 0;
    for (const auto& sfx : all_sfx) {
        const std::string& p = grids[sfx];
        const FileStamp st = file_stamp(p);
        const int64_t ncomp = st.size / (n * n * n * sh.item);
        const std::string mode = copy_mode(root, sfx);
        std::vector<std::pair<std::string, FileStamp>> dep_stamps;     // the mass rule reads these too
        if (mode == "mass" || mode == "mass-den" || mode == "mass-vel" || mode == "gas-mass") {
            const std::string pass = starts_with(sfx, "a_") ? "a_" : "";
            for (const char* dep : mode == "gas-mass" ? std::vector<const char*>{"gasDen"} : std::vector<const char*>{"den", "vel"})
                if (pass + dep != sfx && fs::is_regular_file(root + "." + pass + dep))
                    dep_stamps.emplace_back(pass + dep, file_stamp(root + "." + pass + dep));
        }
        std::vector<Level> outs;
        for (const auto& [lv, sfxs] : todo)
            if (std::find(sfxs.begin(), sfxs.end(), sfx) != sfxs.end()) {
                const std::string part = (fs::path(coarse_dir(root, lv)) / (fs::path(root).filename().generic_string() + "." + sfx + ".partial")).generic_string();
                FILE* f = std::fopen(part.c_str(), "wb");
                if (!f) throw std::runtime_error("cannot write " + part);
                outs.push_back({lv, f, part});
            }
        try {
            for (const auto& chain : chains) {
                std::vector<Level> wanted;
                for (int lv : chain)
                    for (const auto& o : outs)
                        if (o.lv == lv) wanted.push_back(o);
                if (!wanted.empty()) coarsen_file(root, sfx, p, wanted, n, sh.item, ncomp, mode);
            }
        } catch (...) {
            for (auto& o : outs) {
                std::fclose(o.out);
                std::remove(o.path.c_str());
            }
            throw;
        }
        for (auto& o : outs) std::fclose(o.out);
        bool changed = !(file_stamp(p) == st);
        for (const auto& [dep, dst] : dep_stamps) changed = changed || !(file_stamp(root + "." + dep) == dst);
        if (changed) {                                   // written meanwhile: not vouched for
            for (auto& o : outs) std::remove(o.path.c_str());
            continue;
        }
        for (auto& o : outs) {
            const std::string final = o.path.substr(0, o.path.size() - std::string(".partial").size());
            put_in_place(o.path, final);
            json::object rec;
            rec["size"] = st.size;
            rec["mtime_ns"] = st.mtime_ns;
            rec["mode"] = mode;
            if (!dep_stamps.empty()) {
                json::object deps;
                for (const auto& [dep, dst] : dep_stamps) deps[dep] = json::object{{"size", dst.size}, {"mtime_ns", dst.mtime_ns}};
                rec["deps"] = deps;
            }
            stamps[o.lv][sfx] = rec;
        }
        written++;
    }
    for (const auto& [lv, sfxs] : todo) write_record(lv, stamps[lv]);     // last: the copies are complete
    std::vector<int> done_lv;
    for (const auto& [lv, sfxs] : todo) done_lv.push_back(lv);
    std::sort(done_lv.rbegin(), done_lv.rend());
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char b[128];
    std::snprintf(b, sizeof b, " (%s) in %.0f s", gb::disk(need).c_str(), secs);
    return root + ": " + std::to_string(written) + " grids at " + levels_text(done_lv) + b;
}

}  // namespace

bool coarse_copies_missing(const std::string& root) {
    return !work_of(root, std::vector<int>(kCoarseLevels.begin(), kCoarseLevels.end()), false).todo.empty();
}

int run_coarse(int argc, char** argv) {
    std::vector<std::string> outputs;
    std::vector<int> levels(kCoarseLevels.begin(), kCoarseLevels.end());
    bool force = false;
    po::options_description opts(
        "lamina coarse <output>... [options]\n\n"
        "Coarse copies of an output's grids for Explore, in '<folder>/coarse<L>': the mean over blocks of cells, or every flag "
        "set in them. The run drivers make them after each run. <output> is '<folder>/<prefix>'.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("levels", po::value(&levels)->multitoken(), "the coarse grids' cells a side (default: 512 256)")
        ("force", po::bool_switch(&force), "write copies that are up to date again");
    po::options_description hidden;
    hidden.add_options()("outputs", po::value(&outputs)->multitoken());
    po::positional_options_description pos;
    pos.add("outputs", -1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("coarse", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help") || outputs.empty()) {
        std::cout << opts << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    int failed = 0;     // each output on its own: one that fails is reported, the rest are still written
    for (const auto& o : outputs) {
        try {
            std::cout << write_output(o, levels, force) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << o << ": " << e.what() << std::endl;
            failed++;
        }
    }
    if (failed && outputs.size() > 1)
        std::cerr << "lamina coarse: " << failed << " of " << outputs.size() << " outputs failed (above)" << std::endl;
    return failed ? 1 : 0;
}

}  // namespace lamina
