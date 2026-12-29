#include "void_tables.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <list>
#include <mutex>
#include <stdexcept>

#include "../base/h5util.h"
#include "../../gb_units.h"
#include "../grids/pointstack.h"
#include "../base/table_io.h"
#include "../base/util.h"

namespace lamina::explore::tables {
namespace {

namespace fs = std::filesystem;
constexpr int kVersion = 3;            // of the tables: another makes them again
constexpr double kDiskCap = 20e9;      // bytes of kept tables: 0.15 GB each with cells, two or three a snapshot
constexpr size_t kInMemory = 3;

std::string file_of(const std::string& kind, const std::string& first, const std::vector<std::string>& files, double sigma,
                    const std::string& more) {
    std::string key = kind + std::to_string(kVersion);
    for (const std::string& f : files) {
        const FileStamp st = file_stamp(f);
        key += "|" + canonical_path(f) + "|" + std::to_string(st.size) + "|" + std::to_string(st.mtime_ns);
    }
    key += "|" + fmt_g(sigma, 9) + "|" + more;
    return cache_root() + "/tables/" + kind + "." + fs::path(first).parent_path().filename().generic_string() + "." + fmt_g(sigma, 4) + "Mpc." +
           sha1_hex(key.data(), key.size()).substr(0, 16) + ".hdf5";
}

std::vector<std::array<double, 3>> points(const TableReader& t, const std::string& name) {
    const std::vector<double> x = t.f64(name);
    std::vector<std::array<double, 3>> p(x.size() / 3);
    for (size_t i = 0; i < p.size(); i++) p[i] = {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
    return p;
}

template <class T>
std::vector<T> whole(const TableReader& t, const std::string& name, hid_t type, size_t n) {
    const h5::Gate gate;
    const h5::Id d = h5::open_dataset(t.id(), name);
    size_t have = 1;
    for (const auto x : h5::shape_of(d).dims) have *= size_t(x);
    if (have != n) throw std::runtime_error("not a table of voids: " + name);
    std::vector<T> v(n);
    if (n && H5Dread(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) < 0) throw std::runtime_error("cannot read " + name);
    return v;
}

Cells cells(const TableReader& t, size_t rows) {
    Cells c;
    if (!t.has("cells_label")) return c;
    c.m = t.attr_i64("cells");
    const size_t n = size_t(c.m) * size_t(c.m) * size_t(c.m);
    c.label = whole<int32_t>(t, "cells_label", H5T_NATIVE_INT32, n);
    c.delta = whole<float>(t, "cells_delta", H5T_NATIVE_FLOAT, n);
    for (const int32_t l : c.label)
        if (l < 0 || size_t(l) >= rows) throw std::runtime_error("not a table of voids: cells_label");
    return c;
}

template <class T, class F>
std::shared_ptr<const T> through(std::list<std::pair<std::string, std::shared_ptr<const T>>>& memory, std::mutex& lock,
                                 const std::string& file, F read) {
    {
        std::lock_guard<std::mutex> l(lock);
        for (auto it = memory.begin(); it != memory.end(); ++it)
            if (it->first == file) {
                memory.splice(memory.end(), memory, it);
                return memory.back().second;
            }
    }
    std::error_code ec;
    std::shared_ptr<const T> t;
    try {
        t = std::make_shared<const T>(read(file));
    } catch (const std::runtime_error&) {        // (cut short: a full disk, a crash; without it the next request makes it anew)
        if (fs::path(file).parent_path() != fs::path(cache_root()) / "tables" || !fs::remove(file, ec)) throw;
        throw std::runtime_error("its kept table was damaged: choose the preset again");
    }
    fs::last_write_time(file, fs::file_time_type::clock::now(), ec);
    std::lock_guard<std::mutex> l(lock);
    memory.emplace_back(file, t);
    while (memory.size() > kInMemory) memory.pop_front();
    return t;
}

// (never destroyed: worker threads may outlive main)
std::mutex& g_lock = *new std::mutex;
std::list<std::pair<std::string, std::shared_ptr<const Tree>>>& g_trees = *new std::list<std::pair<std::string, std::shared_ptr<const Tree>>>;
std::list<std::pair<std::string, std::shared_ptr<const Fates>>>& g_fates = *new std::list<std::pair<std::string, std::shared_ptr<const Fates>>>;

void same_size(size_t n, std::initializer_list<size_t> sizes) {
    for (const size_t s : sizes)
        if (s != n) throw std::runtime_error("not a table of voids: its columns differ in length");
}

Tree tree_from(const std::string& file) {
    const TableReader t(file);
    if (t.attr_str("format") != "lamina-void-tree-1") throw std::runtime_error(file + ": no void tree");
    Tree r;
    r.box = t.attr_f64("box_mpc"), r.sigma = t.attr_f64("sigma_mpc");
    r.network = t.attr_f64("network_density");
    r.pos = points(t, "pos_mpc"), r.wall_pos = points(t, "wall_pos_mpc");
    r.delta = t.f64("delta"), r.wall = t.f64("wall"), r.ratio = t.f64("ratio"), r.above_noise = t.f64("above_noise");
    r.radius = t.f64("radius_mpc");
    r.parent = t.i64("parent"), r.across = t.i64("across"), r.beside = t.i64("beside");
    same_size(r.size(), {r.pos.size(), r.wall_pos.size(), r.wall.size(), r.ratio.size(), r.above_noise.size(), r.radius.size(),
                         r.parent.size(), r.across.size(), r.beside.size()});
    r.cells = cells(t, r.size());
    return r;
}

Fates fates_from(const std::string& file) {
    const TableReader t(file);
    if (t.attr_str("format") != "lamina-void-basins-1") throw std::runtime_error(file + ": no void fates");
    Fates r;
    r.box = t.attr_f64("box_mpc"), r.sigma = t.attr_f64("sigma_mpc");
    r.pos = points(t, "pos_mpc");
    r.delta = t.f64("delta"), r.radius = t.f64("radius_mpc");
    same_size(r.size(), {r.pos.size(), r.radius.size()});
    const std::vector<double> a = t.f64("a"), z = t.f64("redshift");
    same_size(z.size(), {a.size()});
    if (z.empty() || t.attr_i64("ref") != 0) throw std::runtime_error(file + ": no void fates");
    for (size_t s = 0; s < z.size(); s++) {
        const std::string pre = "snap" + std::to_string(s) + "_";
        Fates::Later l;
        l.a = a[s], l.redshift = z[s];
        for (const int64_t c : t.i64(pre + "cls")) l.fate.push_back(c >= 0 && c <= 4 ? Fate(c) : Fate::unknown);
        l.heir = t.i64(pre + "heir"), l.lives_in = t.i64(pre + "lives_in");
        l.core_pos = points(t, pre + "core_pos_mpc");
        same_size(r.size(), {l.fate.size(), l.heir.size(), l.lives_in.size(), l.core_pos.size()});
        l.pos = points(t, pre + "basin_pos_mpc"), l.r08 = t.f64(pre + "basin_r08_mpc");
        same_size(l.pos.size(), {l.r08.size()});
        r.at.push_back(std::move(l));
    }
    r.cells = cells(t, r.size());
    return r;
}

}  // namespace

bool Tree::stands_out(size_t v, double times) const {
    return !std::isfinite(above_noise[v]) ? !(above_noise[v] < 0) : above_noise[v] >= times;
}

double tree_smoothing(double box) { return 10. * box / 512.; }
double inside_smoothing(double box) { return 0.5 * tree_smoothing(box); }
double fates_smoothing(double box) { return std::max(0.5, std::round(2. * 3. * std::sqrt(box / 110.)) / 2.); }

std::string tree_file(const std::string& density, double sigma, int m) {
    return file_of("tree", density, {density}, sigma, std::to_string(m));
}
std::string fates_file(const std::vector<std::string>& densities, double sigma, int m) {
    std::vector<std::string> files = densities;
    for (const std::string& d : densities) files.push_back(particles_file(d));
    return file_of("fates", densities.at(0), files, sigma, std::to_string(m) + "|cells");   // (its radii from every cell)
}
bool kept(const std::string& file) { return file_stamp(file).ok(); }

std::vector<std::string> tree_args(const std::string& density, double sigma, int m, const std::string& file) {
    std::vector<std::string> a{"void-tree", density, "-o", file, "--copies", "--no-map", "--smooth-mpc", py_float_repr(sigma)};
    if (m > 0) a.insert(a.end(), {"--cells", std::to_string(m)});
    return a;
}
std::vector<std::string> fates_args(const std::vector<std::string>& densities, double sigma, int m, const std::string& file) {
    std::vector<std::string> a{"basins"};
    a.insert(a.end(), densities.begin(), densities.end());
    a.insert(a.end(), {"-o", file, "--copies", "--no-map", "--smooth-mpc", py_float_repr(sigma)});
    if (m > 0) a.insert(a.end(), {"--cells", std::to_string(m)});
    return a;
}

std::string particles_file(const std::string& density) {
    return last_answer<std::string>("particles|" + density, [&]() -> std::string {
        const fs::path dir = fs::path(density).parent_path();
        const std::string name = dir.filename().generic_string();
        if (name.rfind("snapdir_", 0) == 0)
            if (const std::string beside = (dir / ("combined_" + name.substr(8) + ".hdf5")).generic_string(); file_stamp(beside).ok()) return beside;
        const auto side = read_json_file(fs::path(density).replace_extension(".gui.json").generic_string());       // (a DMO run's or zoom's are in its output/ folder)
        const auto* file = side && side->is_object() ? side->as_object().if_contains("input_file") : nullptr;
        if (file && file->is_string())
            if (const std::string made_from(file->as_string()); file_stamp(made_from).ok()) return made_from;
        return "";
    }, "");
}

std::string no_particles(const std::string& density) { return particles_file(density).empty() ? "needs the snapshot's particles" : ""; }

std::shared_ptr<const Tree> read_tree(const std::string& file) { return through(g_trees, g_lock, file, tree_from); }
std::shared_ptr<const Fates> read_fates(const std::string& file) { return through(g_fates, g_lock, file, fates_from); }

void prune(const std::string& keep) { prune_kept(keep, kDiskCap); }

namespace {
int64_t held_locked() {
    int64_t b = 0;
    auto of = [](const Cells& c) { return int64_t(c.label.size() * sizeof(int32_t) + c.delta.size() * sizeof(float)); };
    for (const auto& [k, t] : g_trees) b += of(t->cells) + int64_t(t->size() * 14 * sizeof(double));
    for (const auto& [k, t] : g_fates) b += of(t->cells) + int64_t(t->size() * (5 + 9 * t->at.size()) * sizeof(double));
    return b;
}
}  // namespace

int64_t held() {
    std::lock_guard<std::mutex> l(g_lock);
    return held_locked();
}

int64_t drop() {
    std::lock_guard<std::mutex> l(g_lock);
    const int64_t b = held_locked();
    g_trees.clear(), g_fates.clear();
    return b;
}

double need_gb(int64_t n, double sigma_cells, size_t outputs, int64_t particles) {
    int k = 1;                         // (the tools' blocks: at least 8 in a smoothing length)
    while (n % (2 * k) == 0 && sigma_cells / (2 * k) >= 8.) k *= 2;
    // the smoothing's transform beside the grid (12 a cell and its copy), the basins' labels, the reference's kept
    const double cells = std::pow(double(n) / k, 3) * (outputs > 1 ? 36. : 24.);
    // the void of every particle by its ID, and the particles read at a time (tool_basins.cc: 8 million)
    return (cells + (outputs > 1 ? 4. * std::pow(double(particles), 3) + 8e6 * 32 : 0.)) / gb::kMemory;
}

}  // namespace lamina::explore::tables
