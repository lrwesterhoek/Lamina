// lamina quijote: a downloaded Quijote box (quijote.h) into Lamina's own layout, so that the drivers, the void analysis,
// the figures and Explore take it as they take a TNG run:
//   <data root>/Quijote/Quijote-<set>-<run>/snapdir_NNN/combined_NNN.hdf5   one h-free file per snapshot, as 'lamina merge'
//                                          /combined_ics.hdf5               the initial positions PS-DTFE matches by ID
//                                          /quijote.json                    where it came from, its parameters, its lattice
// --get says what to download for a run and how; --list the sets.
//
// The files are read in either of Quijote's formats: HDF5, compressed with Blosc (hdf5_filters.h), or Gadget's binary one
// (gadget_binary.h); of a neutrino run the cold dark matter alone. NNN is the number of the TNG snapshot at the same
// redshift (099 for z = 0), which every default, figure and label goes by; --keep-numbers keeps Quijote's 000 .. 004.
//
// Without the ICs folder the initial positions are the particles' places on the initial grid, found from their IDs: the
// order the IDs were given in (2LPTic numbers a grid of tiles, tile by tile) is the one that puts the particles near
// their places, which a snapshot at any redshift tells beyond doubt (a wrong order is off by half the box).
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <regex>
#include <string>
#include <vector>

#include "../gadget_binary.h"
#include "cli.h"
#include "h5util.h"
#include "quijote.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

void say(const std::string& s) { std::cout << s << std::endl; }
std::string num(double v, int digits = 5) { return fmt_g(v, digits); }
std::string snap3(int n) {
    char b[16];
    std::snprintf(b, sizeof b, "%03d", n);
    return b;
}
[[noreturn]] void stop(const std::string& why) { throw std::runtime_error(why); }

// ------------------------------------------------------------------ one downloaded file
struct Head {
    double box = 0, a = 0, z = 0, om = 0, ol = 0, h = 0, mass = 0;
    int64_t files = 1, n = 0, total = 0;      // particles of type 1: in this file, in the snapshot
    int64_t others = 0;                       // of the other types, in the snapshot
};

struct Block {
    std::vector<float> x, v;
    std::vector<uint64_t> id;
};

class File {
public:
    explicit File(const std::string& path) : path_(path) {
        if (gadgetbin::format_of(path)) {
            bin_.emplace(path);
            const auto& b = bin_->header();
            h_ = Head{b.box, b.time, b.redshift, b.omega0, b.omega_lambda, b.hubble, b.mass[1], b.num_files, b.npart[1], bin_->total(1), 0};
            for (int t : {0, 2, 3, 4, 5}) h_.others += bin_->total(t);
            return;
        }
        try {
            f_ = h5::open_file(path);
        } catch (const h5::Error& e) {
            stop("cannot read " + path + ": " + e.what() + ". An interrupted download? Fetch it again");
        }
        h5::Id g = h5::open_group(f_, "Header");
        auto one = [&](const char* name) {
            const auto v = h5::attr_doubles(g, name);
            if (v.empty()) stop(path + ": an empty header value " + name);
            return v[0];
        };
        auto counts = [&](const char* name) {
            auto v = h5::attr_ints(g, name);
            v.resize(6);
            return v;
        };
        h_.box = one("BoxSize"), h_.a = one("Time"), h_.z = one("Redshift"), h_.om = one("Omega0"), h_.ol = one("OmegaLambda");
        h_.h = one("HubbleParam"), h_.files = int64_t(one("NumFilesPerSnapshot"));
        const auto m = h5::attr_doubles(g, "MassTable");
        h_.mass = m.size() > 1 ? m[1] : 0;
        h_.n = counts("NumPart_ThisFile")[1];
        auto total = counts("NumPart_Total");
        if (h5::has_attr(g, "NumPart_Total_HighWord")) {
            const auto high = counts("NumPart_Total_HighWord");
            for (int t = 0; t < 6; t++) total[size_t(t)] = (total[size_t(t)] & 0xffffffff) + (high[size_t(t)] << 32);
        }
        for (int t = 0; t < 6; t++) (t == 1 ? h_.total : h_.others) += total[size_t(t)];
    }
    const Head& head() const { return h_; }

    // The file's type-1 particles, whole (its compressed blocks may be as large as the file: one read of each dataset)
    void read(Block& b, bool velocities) {
        const size_t n = size_t(h_.n);
        b.x.resize(3 * n);
        b.v.resize(velocities ? 3 * n : 0);
        b.id.resize(n);
        if (n == 0) return;
        if (bin_) {
            using R = gadgetbin::Reader;
            bin_->read(R::Positions, 1, b.x.data());
            if (velocities) bin_->read(R::Velocities, 1, b.v.data());
            if (bin_->has(R::Ids)) bin_->read(R::Ids, 1, b.id.data());
            else b.id.clear();
            return;
        }
        auto get = [&](const char* name, hsize_t cols, hid_t type, void* to) {
            h5::Id d = h5::open_dataset(f_, std::string("PartType1/") + name);
            const auto s = h5::shape_of(d);
            if (s.rows() != n || s.row_elems() != cols)
                stop(path_ + ": PartType1/" + name + " holds " + std::to_string(s.rows()) + " x " + std::to_string(s.row_elems()) +
                     " values, " + std::to_string(n) + " x " + std::to_string(cols) + " expected");
            try {
                h5::read_rows(d, 0, n, type, to);
            } catch (const h5::Error& e) {
                stop("cannot read PartType1/" + std::string(name) + " of " + path_ + ": " + e.what());
            }
        };
        get("Coordinates", 3, H5T_NATIVE_FLOAT, b.x.data());
        if (velocities) get("Velocities", 3, H5T_NATIVE_FLOAT, b.v.data());
        if (h5::exists(f_, "PartType1/ParticleIDs")) get("ParticleIDs", 1, H5T_NATIVE_UINT64, b.id.data());
        else b.id.clear();
    }

private:
    std::string path_;
    Head h_;
    std::optional<gadgetbin::Reader> bin_;
    h5::Id f_;
};

// ------------------------------------------------------------------ what a folder holds
struct Snapshot {
    std::vector<std::string> files;   // by their number
    int own = -1;                     // Quijote's number; -1: the initial conditions
    Head head;                        // the first file's
};

// <stem>.K[.hdf5] and <stem>[.hdf5] of a folder, by K; 'stem' is a pattern with one group, the snapshot's number
std::map<std::string, std::map<int, std::string>> numbered(const fs::path& dir, const std::string& stem) {
    static const std::string tail = "(?:\\.([0-9]{1,5}))?(?:\\.(?:hdf5|h5))?";
    const std::regex re(stem + tail, std::regex::icase);
    std::map<std::string, std::map<int, std::string>> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().generic_string();
        std::smatch m;
        if (!e.is_regular_file(ec) || !std::regex_match(name, m, re)) continue;
        out[m[1].str()][m[2].matched ? std::stoi(m[2].str()) : 0] = e.path().generic_string();
    }
    return out;
}

// The files as one snapshot: all that the header promises, of one box and one time
Snapshot whole(const std::map<int, std::string>& files, int own) {
    Snapshot s;
    s.own = own;
    const std::string what = own < 0 ? "the initial conditions" : "snapshot " + snap3(own);
    s.head = File(files.begin()->second).head();
    const int64_t n = std::max<int64_t>(1, s.head.files);
    for (int k = 0; k < n; k++) {
        const auto it = files.find(k);
        if (it == files.end())
            stop(what + ": file " + std::to_string(k) + " of " + std::to_string(n) + " is not in " +
                 fs::path(files.begin()->second).parent_path().generic_string() + ". An unfinished download? Fetch the folder again");
        s.files.push_back(it->second);
    }
    if (!(s.head.box > 0) || !(s.head.h > 0.3 && s.head.h < 1.2) || !(s.head.a > 0) || s.head.total <= 0)
        stop(what + ": its header makes no sense (box " + num(s.head.box) + ", h " + num(s.head.h) + ", scale factor " +
             num(s.head.a) + ", " + std::to_string(s.head.total) + " particles)");
    if (!(s.head.mass > 0)) stop(what + ": its header gives the dark matter particles no mass");
    return s;
}

struct Run {
    std::string folder, cosmology, realization;
    std::map<int, std::map<int, std::string>> snaps;    // Quijote's number -> files
    std::map<int, std::string> ics;
};

std::optional<Run> run_of(const fs::path& dir) {
    Run r;
    r.folder = py_path(dir.generic_string());
    std::vector<fs::path> dirs = {dir};
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().generic_string();
        std::string low = name;
        for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (!e.is_directory(ec)) continue;
        if (low.rfind("snapdir_", 0) == 0) dirs.push_back(e.path());
        if (low == "ics") {
            for (auto& [none, files] : numbered(e.path(), "ics()")) r.ics = files;
        }
    }
    for (const auto& d : dirs)
        for (auto& [n, files] : numbered(d, "snap(?:shot)?_([0-9]{3,4})")) r.snaps.emplace(std::stoi(n), files);
    if (r.snaps.empty() && r.ics.empty()) return std::nullopt;
    const fs::path full = fs::weakly_canonical(dir, ec);
    r.realization = full.filename().generic_string();
    r.cosmology = full.parent_path().filename().generic_string();
    return r;
}

// The runs in a folder: itself, or the ones below it (Snapshots/<set>/<run>)
void find_runs(const fs::path& dir, int depth, std::vector<Run>& out) {
    if (auto r = run_of(dir)) {
        out.push_back(std::move(*r));
        return;
    }
    if (depth == 0) return;
    std::vector<fs::path> below;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec))
        if (e.is_directory(ec)) below.push_back(e.path());
    std::sort(below.begin(), below.end());
    for (const auto& d : below) find_runs(d, depth - 1, out);
}

// ------------------------------------------------------------------ writing
struct Options {
    std::string out, cosmology, realization;
    std::vector<int> snaps;
    bool keep_numbers = false, no_ics = false, lattice_ics = false, force = false, delete_source = false, dry = false;
    quijote::Params p{0, 0, 0, 0, 0, 0, 0};            // from the command line (0: not given)
};

void write_header(hid_t file, const Head& h, const quijote::Params& p, double w, int64_t n, bool mass) {
    h5::Id g = h5::create_group(file, "Header");
    h5::set_attr_f64(g, "BoxSize", h.box / h.h);
    h5::set_attr_f64(g, "HFreeUnits", h.h);
    h5::set_attr_f64(g, "HubbleParam", h.h);
    h5::set_attr_f64(g, "MassTable", {0, mass ? h.mass / h.h : 0, 0, 0, 0, 0}, {6});
    h5::set_attr_i64(g, "NumFilesPerSnapshot", 1);
    h5::set_attr_i64(g, "NumPart_ThisFile", {0, n, 0, 0, 0, 0}, {6});
    h5::set_attr_i64(g, "NumPart_Total", {0, n, 0, 0, 0, 0}, {6});
    h5::set_attr_u32(g, "NumPart_Total_HighWord", std::vector<uint32_t>(6, 0), {6});
    h5::set_attr_f64(g, "Omega0", h.om);
    h5::set_attr_f64(g, "OmegaLambda", h.ol);
    h5::set_attr_f64(g, "Redshift", h.z);
    h5::set_attr_f64(g, "Time", h.a);
    // what theory.cc's snapshot_cosmology reads besides (Planck 2015's where it is not there)
    if (p.omega_b > 0) h5::set_attr_f64(g, "OmegaBaryon", p.omega_b);
    if (p.sigma8 > 0) h5::set_attr_f64(g, "Sigma8", p.sigma8);
    if (p.n_s > 0) h5::set_attr_f64(g, "SpectralIndex", p.n_s);
    if (w != -1) h5::set_attr_f64(g, "DarkEnergyW0", w), h5::set_attr_f64(g, "DarkEnergyWa", 0.0);
}

// 'body' writes '<path>.partial', which gets its name once it is whole, on the disk and has passed 'check' (which throws)
using Check = std::function<void(const std::string&)>;
template <class F>
void put(const std::string& path, F&& body, const Check& check = {}) {
    const std::string partial = path + ".partial";
    std::error_code ec;
    try {
        h5::Id f = h5::create_file(partial);
        body(f);
        if (!f.close()) stop("cannot finish " + partial + ": " + h5::error_text());
        full_flush_path(partial);
        if (check) check(partial);
        put_in_place(partial, path);
    } catch (...) {
        fs::remove(partial, ec);
        throw;
    }
}

// Positions over h, inside the box [0, L) as float32; how many were no numbers, or further outside the box than a drift
// step leaves them
int64_t h_free(std::vector<float>& x, double box, double h) {
    const double L = box / h;
    int64_t bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (int64_t i = 0; i < int64_t(x.size()); i++) {
        double v = double(x[size_t(i)]);
        if (!(v > -0.01 * box && v < 1.01 * box)) {
            bad++;
            continue;
        }
        v /= h;
        if (v < 0) v += L;
        if (v >= L) v -= L;
        float f = float(v);
        if (double(f) >= L) f = 0;
        x[size_t(i)] = f;
    }
    return bad;
}

int64_t not_finite(const std::vector<float>& v) {
    int64_t bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (int64_t i = 0; i < int64_t(v.size()); i++) bad += !std::isfinite(v[size_t(i)]);
    return bad;
}

// Every ID once, 1 .. n (or 0 .. n - 1; with neutrinos up to 'last'): what a whole download holds, and no other
class IdCheck {
public:
    explicit IdCheck(int64_t last) : n_(uint64_t(last)), bits_(size_t(last) / 64 + 2) {}
    void add(const std::vector<uint64_t>& id) {
        for (const uint64_t i : id) {
            if (i > n_) {
                out_++;
                continue;
            }
            uint64_t& w = bits_[size_t(i / 64)];
            const uint64_t bit = uint64_t(1) << (i % 64);
            if (w & bit) twice_++;
            w |= bit;
        }
    }
    void done(const std::string& what) const {
        if (twice_) stop(what + ": " + std::to_string(twice_) + " particle IDs are there twice. Files of two snapshots mixed? Fetch it again");
        if (out_) say("  its IDs are not 1 .. " + std::to_string(n_) + " (" + std::to_string(out_) + " above): kept as they are");
    }

private:
    uint64_t n_;
    int64_t twice_ = 0, out_ = 0;
    std::vector<uint64_t> bits_;
};

// A snapshot's files as one h-free file (the velocities in Gadget's own units, km/s over sqrt(a), as TNG's)
void convert(const Snapshot& s, const std::string& path, const quijote::Params& p, double w, bool ics, const Check& check = {}) {
    const std::string what = ics ? "the initial conditions" : "snapshot " + snap3(s.own);
    const int64_t total = s.head.total;
    const double need = double(total) * (ics ? 20 : 32) * 1.01, room = disk_free_bytes(fs::path(path).parent_path().generic_string());
    if (room > 0 && need > room) stop(what + " needs " + gb_text(need) + " in " + fs::path(path).parent_path().generic_string() + ", which has " + gb_text(room) + " free");
    put(path, [&](hid_t f) {
        write_header(f, s.head, p, w, total, true);
        h5::Id g = h5::create_group(f, "PartType1");
        h5::Id dx = h5::create_dataset(g, "Coordinates", H5T_NATIVE_FLOAT, {hsize_t(total), 3});
        h5::Id di, dv;
        if (!ics) dv = h5::create_dataset(g, "Velocities", H5T_NATIVE_FLOAT, {hsize_t(total), 3});
        Block b;
        IdCheck ids(total + s.head.others);
        int64_t at = 0;
        bool none = false;
        for (size_t k = 0; k < s.files.size(); k++) {
            File in(s.files[k]);
            const Head& h = in.head();
            if (h.total != total || h.box != s.head.box || std::abs(h.a - s.head.a) > 1e-6 * s.head.a)
                stop(what + ": " + s.files[k] + " is of another snapshot than " + s.files[0]);
            if (at + h.n > total) stop(what + ": its files hold more particles than the " + std::to_string(total) + " their headers give");
            in.read(b, !ics);
            if (const int64_t bad = h_free(b.x, h.box, h.h))
                stop(what + ": " + std::to_string(bad) + " coordinates of " + s.files[k] + " are outside the box or not numbers: a damaged file, fetch it again");
            if (const int64_t bad = not_finite(b.v))
                stop(what + ": " + std::to_string(bad) + " velocities of " + s.files[k] + " are not numbers: a damaged file, fetch it again");
            h5::write_rows(dx, hsize_t(at), hsize_t(h.n), H5T_NATIVE_FLOAT, b.x.data());
            if (!ics) h5::write_rows(dv, hsize_t(at), hsize_t(h.n), H5T_NATIVE_FLOAT, b.v.data());
            if (h.n > 0 && b.id.empty()) none = true;
            if (!none) {
                if (!di.ok()) di = h5::create_dataset(g, "ParticleIDs", H5T_NATIVE_UINT64, {hsize_t(total)});
                h5::write_rows(di, hsize_t(at), hsize_t(h.n), H5T_NATIVE_UINT64, b.id.data());
                ids.add(b.id);
            }
            at += h.n;
            const size_t of = s.files.size(), every = (of + 7) / 8;      // (initial conditions come in up to 128 files)
            if ((k + 1) % every == 0 || k + 1 == of)
                say("  [" + std::to_string(k + 1) + "/" + std::to_string(of) + "] " + fs::path(s.files[k]).filename().generic_string() + ": " +
                    std::to_string(at) + " particles so far");
        }
        if (at != total) stop(what + ": its files hold " + std::to_string(at) + " of the " + std::to_string(total) + " particles their headers give");
        if (none) stop(what + ": its files hold no particle IDs, which PS-DTFE and the particle tracking match particles by. (Quijote's pages "
                              "say that the IDs may be left out one day.) Standard DTFE reads the files as they are: " + s.files[0]);
        ids.done(what);
    }, check);
}

// Why a file that is there already is not the one 'convert' makes of this snapshot ("": it is): the header, and the first
// and the last of the downloaded files' particles, which stand in it in their order
std::string not_of(const std::string& path, const Snapshot& s) try {
    h5::Id f = h5::open_file(path), g = h5::open_group(f, "Header");
    const auto v = [&](const char* name) { return h5::attr_doubles(g, name).at(0); };
    const Head& h = s.head;
    const int64_t n = h5::attr_ints(g, "NumPart_ThisFile").at(1);
    const auto off = [](double a, double b, double by) { return std::abs(a - b) > by * std::max(1.0, std::abs(b)); };
    if (n != h.total) return "it has " + std::to_string(n) + " particles, the download " + std::to_string(h.total);
    if (off(v("BoxSize"), h.box / h.h, 1e-6) || off(v("HubbleParam"), h.h, 1e-6) || off(v("Omega0"), h.om, 1e-6)) return "its box or cosmology is another";
    if (off(v("Time"), h.a, 1e-6)) return "it is of z = " + num(1 / v("Time") - 1, 4) + ", the download of z = " + num(1 / h.a - 1, 4);
    h5::Id dx = h5::open_dataset(f, "PartType1/Coordinates"), di = h5::open_dataset(f, "PartType1/ParticleIDs");
    const double L = h.box / h.h;
    Block b;
    std::vector<float> x;
    std::vector<uint64_t> id;
    for (const bool last : {false, true}) {
        File in(last ? s.files.back() : s.files.front());
        const int64_t m = in.head().n, take = std::min<int64_t>(m, 1 << 20);
        if (take == 0) continue;
        in.read(b, false);
        h_free(b.x, h.box, h.h);
        x.resize(size_t(3 * take)), id.resize(size_t(take));
        const int64_t skip = last ? m - take : 0, at = last ? n - take : 0;
        h5::read_rows(dx, hsize_t(at), hsize_t(take), H5T_NATIVE_FLOAT, x.data());
        h5::read_rows(di, hsize_t(at), hsize_t(take), H5T_NATIVE_UINT64, id.data());
        for (int64_t i = 0; i < take; i++) {
            bool same = b.id.empty() || b.id[size_t(skip + i)] == id[size_t(i)];
            for (int64_t d = 0; d < 3 && same; d++) {
                const double e = double(b.x[size_t(3 * (skip + i) + d)]) - double(x[size_t(3 * i + d)]);
                same = std::abs(e - L * std::round(e / L)) < 1e-6 * L;
            }
            if (!same) return "its particles are not the download's";
        }
    }
    return "";
} catch (const h5::Error& e) {
    return std::string("it cannot be read (") + e.what() + ")";
}

// ------------------------------------------------------------------ the initial grid
// The axes' orders, slowest first
constexpr int kOrders[6][3] = {{0, 1, 2}, {2, 1, 0}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}};
std::string axes(int order) {
    std::string s;
    for (const int d : kOrders[order]) s += "xyz"[d];
    return s;
}

struct Lattice {
    int n = 0, tiles = 1;         // n^3 places in tiles^3 tiles
    // ID - 1 = tile * m^3 + (a m + b) m + c, the tiles numbered likewise: which axis a, b, c are, in a tile (as the start
    // file has its particles) and among the tiles (as the program that repeats it goes; 2LPTic: xyz)
    int in = 0, among = 0;
    int64_t first = 1;            // the lowest ID
    // a run with neutrinos may number both kinds tile by tile (2LPTic does, from one start file with both): the dark
    // matter then has each second m^3 of the IDs, from the first (0) or the second (1) on. -1: it has 1 .. n^3
    int half = -1;
    double shift[3] = {0, 0, 0};  // of the grid from the origin, in cells
    double rms = 0;               // the particles' distance from their places, their mean one taken off, in Mpc (h-free)
    double velocity = 0;          // the velocities over linear theory's for these displacements (0: not looked at)
    int64_t in_tile() const { return int64_t(n / tiles) * (n / tiles) * (n / tiles); }
    int64_t id(int64_t k) const {                        // of the k-th place, tile by tile
        const int64_t M = in_tile();
        return first + (half < 0 ? k : (2 * (k / M) + half) * M + k % M);
    }
    void place(int64_t id, int64_t c[3]) const {
        const int64_t m = n / tiles, M = m * m * m, i = id - first, t = i / (half < 0 ? M : 2 * M), r = i % M;
        const int *of = kOrders[among], *at = kOrders[in];
        c[of[0]] = t / (tiles * tiles) * m, c[of[1]] = t / tiles % tiles * m, c[of[2]] = t % tiles * m;
        c[at[0]] += r / (m * m), c[at[1]] += r / m % m, c[at[2]] += r % m;
    }
    // x slowest throughout: the order that PS-DTFE's curved cells take the IDs in (--ps-lattice-ids, --ps-lattice-tiles)
    bool plain() const { return in == 0 && among == 0 && half < 0; }
};

// The order of a converted file's IDs, from some 250000 of its particles all over the file; nullopt when none fits
std::optional<Lattice> find_lattice(const std::string& path, std::string& why) {
    h5::Id f = h5::open_file(path);
    h5::Id g = h5::open_group(f, "Header");
    const double L = h5::attr_doubles(g, "BoxSize").at(0), a = h5::attr_doubles(g, "Time").at(0), h = h5::attr_doubles(g, "HubbleParam").at(0),
                 om = h5::attr_doubles(g, "Omega0").at(0), ol = h5::attr_doubles(g, "OmegaLambda").at(0);
    const int64_t total = h5::attr_ints(g, "NumPart_ThisFile").at(1);
    const int n = int(std::llround(std::cbrt(double(total))));
    if (int64_t(n) * n * n != total) return why = std::to_string(total) + " particles are not a cube of a whole number", std::nullopt;
    const int64_t pieces = std::min<int64_t>(256, total), rows = std::min<int64_t>(1024, total / pieces);
    std::vector<float> x(size_t(3 * pieces * rows)), v;
    std::vector<uint64_t> id(size_t(pieces * rows));
    h5::Id dx = h5::open_dataset(f, "PartType1/Coordinates"), di = h5::open_dataset(f, "PartType1/ParticleIDs");
    const bool moving = h5::exists(f, "PartType1/Velocities");
    h5::Id dv;
    if (moving) dv = h5::open_dataset(f, "PartType1/Velocities"), v.resize(x.size());
    for (int64_t k = 0; k < pieces; k++) {
        const hsize_t lo = hsize_t((total - rows) * k / std::max<int64_t>(1, pieces - 1));
        h5::read_rows(dx, lo, hsize_t(rows), H5T_NATIVE_FLOAT, &x[size_t(3 * k * rows)]);
        h5::read_rows(di, lo, hsize_t(rows), H5T_NATIVE_UINT64, &id[size_t(k * rows)]);
        if (moving) h5::read_rows(dv, lo, hsize_t(rows), H5T_NATIVE_FLOAT, &v[size_t(3 * k * rows)]);
    }
    const auto [lo, hi] = std::minmax_element(id.begin(), id.end());
    if (int64_t(*hi) > 2 * total) return why = "the IDs go above twice the " + std::to_string(total) + " particles", std::nullopt;
    const bool both = int64_t(*hi) > total;              // the neutrinos' IDs are in between, or before
    Lattice best;
    best.n = n;
    best.first = *lo == 0 ? 0 : 1;
    const double cell = L / n;
    auto wrap = [L](double d) { return d - L * std::round(d / L); };
    double least = 1e300, next = 1e300;
    for (int t = 1; t <= n / 2; t++) {
        if (n % t) continue;
        for (int order = 0; order < (t == 1 ? 6 : 36); order++) {
            Lattice c = best;
            c.tiles = t, c.in = order % 6, c.among = order / 6;
            if (both) {
                const int64_t M = c.in_tile();
                c.half = int((int64_t(id[0]) - c.first) / M % 2);
                if (std::any_of(id.begin(), id.end(), [&](uint64_t i) { return (int64_t(i) - c.first) / M % 2 != c.half; })) continue;
            }
            double s = 0;
            for (size_t i = 0; i < id.size(); i++) {
                int64_t q[3];
                c.place(int64_t(id[i]), q);
                for (int d = 0; d < 3; d++) {
                    const double e = wrap(double(x[3 * i + size_t(d)]) - double(q[d]) * cell);
                    s += e * e;
                }
            }
            if (s < least) next = least, least = s, best = c;
            else next = std::min(next, s);
        }
    }
    best.rms = least < 1e300 ? std::sqrt(least / double(id.size())) : L;
    const auto none = [&](const std::string& more = "") {
        return why = "no order of the IDs puts the particles near an initial grid (the best is " + num(best.rms / 1e3, 3) + " Mpc off" + more + ")", std::nullopt;
    };
    if (best.rms > 0.15 * L || next < 1.02 * least) return none();
    // the grid's shift: the mean displacement of a periodic box is none, so what is left is the grid's own (0 and 1/2 are usual)
    double mean[3] = {0, 0, 0}, drift[3] = {0, 0, 0};
    std::vector<double> e(x.size());
    for (size_t i = 0; i < id.size(); i++) {
        int64_t q[3];
        best.place(int64_t(id[i]), q);
        for (size_t d = 0; d < 3; d++) mean[d] += e[3 * i + d] = wrap(double(x[3 * i + d]) - double(q[d]) * cell);
        for (size_t d = 0; d < 3 && moving; d++) drift[d] += double(v[3 * i + d]);
    }
    for (size_t d = 0; d < 3; d++) mean[d] /= double(id.size()), drift[d] /= double(id.size());
    double left = 0, vp = 0, pp = 0;
    for (size_t d = 0; d < 3; d++) best.shift[d] = mean[d] / cell;
    // a = 1/128: the displacements are a small part of a cell, so the shift is known; later the few particles
    // looked at leave it open by a cell or so, and PS-DTFE does not mind it (it moves every initial position alike)
    for (double& s : best.shift) s = a < 0.02 ? std::round(100 * s) / 100 : 0.0;
    const double e2 = om / (a * a * a) + (1 - om - ol) / (a * a) + ol, growth = std::pow(om / (a * a * a) / e2, 0.55);
    for (size_t i = 0; i < x.size(); i++) {
        const double d = e[i] - mean[i % 3];         // (whatever the grid's shift is, it is no displacement)
        left += d * d;
        // km/s of a comoving kpc: a H f; Gadget's velocities are those over sqrt(a)
        const double lin = a * 0.1 * h * std::sqrt(e2) * growth * d;
        if (moving) vp += (double(v[i]) - drift[i % 3]) * std::sqrt(a) * lin, pp += lin * lin;
    }
    best.rms = std::sqrt(left / double(id.size())) / 1e3;
    if (moving && pp > 0) best.velocity = vp / pp;
    // a true displacement has linear theory's velocity along it (sqrt(a) of it in a file in km/s); the distance from a wrong
    // place in the right tile has none. Without velocities (the initial conditions) there has hardly been one yet.
    if (moving && !(best.velocity > 0.4 * std::sqrt(a) && best.velocity < 2.5)) {
        best.rms *= 1e3;
        return none(", with " + num(best.velocity, 2) + " times the velocity such a displacement would have");
    }
    if (!moving && a < 0.02 && best.rms * 1e3 > 0.7 * cell) return best.rms *= 1e3, none();
    return best;
}

// Whether a file of initial positions numbers its particles as a snapshot does: some 250000 of the snapshot's, looked up by
// their IDs, must lie near (right ones moved by some 10 Mpc, wrong ones by half the box). Throws when they do not.
void must_match(const std::string& snapshot, const std::string& ics) {
    std::vector<std::pair<uint64_t, std::array<float, 3>>> some;
    double L = 0;
    {
        h5::Id f = h5::open_file(snapshot), g = h5::open_group(f, "Header");
        L = h5::attr_doubles(g, "BoxSize").at(0);
        const int64_t n = h5::attr_ints(g, "NumPart_ThisFile").at(1), pieces = std::min<int64_t>(256, n), rows = std::min<int64_t>(1024, n / pieces);
        h5::Id dx = h5::open_dataset(f, "PartType1/Coordinates"), di = h5::open_dataset(f, "PartType1/ParticleIDs");
        std::vector<float> x(size_t(3 * rows));
        std::vector<uint64_t> id(size_t(rows), 0);
        for (int64_t k = 0; k < pieces; k++) {
            const hsize_t lo = hsize_t((n - rows) * k / std::max<int64_t>(1, pieces - 1));
            h5::read_rows(dx, lo, hsize_t(rows), H5T_NATIVE_FLOAT, x.data());
            h5::read_rows(di, lo, hsize_t(rows), H5T_NATIVE_UINT64, id.data());
            for (size_t i = 0; i < size_t(rows); i++) some.push_back({id[i], {x[3 * i], x[3 * i + 1], x[3 * i + 2]}});
        }
    }
    std::sort(some.begin(), some.end());
    some.erase(std::unique(some.begin(), some.end()), some.end());
    h5::Id f = h5::open_file(ics), g = h5::open_group(f, "Header");
    const int64_t n = h5::attr_ints(g, "NumPart_ThisFile").at(1), block = 1 << 22;
    if (std::abs(h5::attr_doubles(g, "BoxSize").at(0) - L) > 1e-6 * L) stop("the initial positions in " + ics + " are of another box than the snapshots");
    h5::Id dx = h5::open_dataset(f, "PartType1/Coordinates"), di = h5::open_dataset(f, "PartType1/ParticleIDs");
    std::vector<float> x;
    std::vector<uint64_t> id;
    double sum = 0;
    int64_t found = 0;
    for (int64_t lo = 0; lo < n; lo += block) {
        const int64_t m = std::min(block, n - lo);
        x.resize(size_t(3 * m)), id.resize(size_t(m));
        h5::read_rows(dx, hsize_t(lo), hsize_t(m), H5T_NATIVE_FLOAT, x.data());
        h5::read_rows(di, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, id.data());
#pragma omp parallel for reduction(+ : sum, found)
        for (int64_t i = 0; i < m; i++) {
            const auto it = std::lower_bound(some.begin(), some.end(), id[size_t(i)], [](const auto& a, uint64_t b) { return a.first < b; });
            if (it == some.end() || it->first != id[size_t(i)]) continue;
            found++;
            for (size_t d = 0; d < 3; d++) {
                const double e = double(it->second[d]) - double(x[size_t(3 * i) + d]);
                sum += std::pow(e - L * std::round(e / L), 2);
            }
        }
    }
    if (found < int64_t(some.size())) stop("the initial positions in " + ics + " lack some of the snapshots' particle IDs: they are of another box");
    if (const double rms = std::sqrt(sum / double(found)); rms > 0.15 * L)
        stop("the initial positions in " + ics + " number the particles in another order than the snapshots, or are of another box: the same ID is " +
             num(rms / 1e3, 3) + " Mpc away on average");
}

std::string order_text(const Lattice& l) {
    const std::string in = l.in ? " (" + axes(l.in) + ", slowest first)" : "";
    if (l.tiles == 1) return "row by row" + in;
    return "in " + std::to_string(l.tiles) + "^3 tiles of " + std::to_string(l.n / l.tiles) + "^3" + in + ", tile by tile" +
           (l.among ? " (" + axes(l.among) + ")" : "") + (l.half < 0 ? "" : ", the neutrinos' in between");
}

// combined_ics.hdf5 from the grid alone: every ID at its place
void write_lattice_ics(const std::string& path, const Lattice& l, const Head& h, const quijote::Params& p, double w) {
    const int64_t n = l.n, total = n * n * n;
    const double room = disk_free_bytes(fs::path(path).parent_path().generic_string()), need = double(total) * 20 * 1.01;
    if (room > 0 && need > room) stop("the initial positions need " + gb_text(need) + ", " + gb_text(room) + " is free");
    put(path, [&](hid_t f) {
        Head at = h;
        at.a = 1. / 128, at.z = 127;
        write_header(f, at, p, w, total, true);
        h5::Id g = h5::create_group(f, "PartType1");
        h5::Id dx = h5::create_dataset(g, "Coordinates", H5T_NATIVE_FLOAT, {hsize_t(total), 3});
        h5::Id di = h5::create_dataset(g, "ParticleIDs", H5T_NATIVE_UINT64, {hsize_t(total)});
        const double L = h.box / h.h;
        const int64_t block = 1 << 22;
        std::vector<float> x;
        std::vector<uint64_t> id;
        for (int64_t lo = 0; lo < total; lo += block) {
            const int64_t m = std::min(block, total - lo);
            x.resize(size_t(3 * m)), id.resize(size_t(m));
#pragma omp parallel for
            for (int64_t i = 0; i < m; i++) {
                int64_t c[3];
                id[size_t(i)] = uint64_t(l.id(lo + i));
                l.place(l.id(lo + i), c);
                for (int d = 0; d < 3; d++) {
                    double q = (double(c[d]) + l.shift[d]) / double(n);
                    q -= std::floor(q);
                    const float v = float(q * L);
                    x[size_t(3 * i + d)] = double(v) >= L ? 0.0f : v;
                }
            }
            h5::write_rows(dx, hsize_t(lo), hsize_t(m), H5T_NATIVE_FLOAT, x.data());
            h5::write_rows(di, hsize_t(lo), hsize_t(m), H5T_NATIVE_UINT64, id.data());
        }
    });
}

// ------------------------------------------------------------------ a run's parameters
constexpr const char* kUnknown = "not known";
constexpr const char* kGiven = "the command line";

// What an earlier run recorded in quijote.json, and where it had it from ("": nothing)
quijote::Params recorded(const json::object& before, const Head& h, std::string& from) {
    from = "";
    if (!before.contains("parameters") || !before.at("parameters").is_object()) return {};
    const auto& j = before.at("parameters").as_object();
    const auto get = [&](const char* name, double none) { return j.contains(name) && j.at(name).is_number() ? json_num(j.at(name)) : none; };
    if (std::abs(get("omega_m", 0) - h.om) > 1e-6 || std::abs(get("h", 0) - h.h) > 1e-6 || !j.contains("from") || !j.at("from").is_string()) return {};
    if (const std::string f = json_str(j.at("from")); f != kUnknown) from = f;
    return {h.om, get("omega_b", 0), h.h, get("n_s", 0), get("sigma8", 0), get("sum_m_nu_ev", 0), get("w", -1)};
}

// The command line's (now, or in an earlier run on this box), else the run's own Cosmo_params.dat (the hypercubes), else
// the set's, else whatever an earlier run recorded
quijote::Params params_of(const Run& r, const Options& o, const quijote::Set* set, const Head& h, const json::object& before, std::string& source) {
    std::string noted;
    const quijote::Params had = recorded(before, h, noted);
    quijote::Params p{0, 0, 0, 0, 0, 0, -1};
    source = "";
    if (noted.find(kGiven) != std::string::npos) p = had, source = noted;
    std::vector<std::string> places = {r.folder, r.folder + "/ICs"};
    for (const auto& [n, files] : r.snaps) places.push_back(fs::path(files.begin()->second).parent_path().generic_string());
    for (size_t i = 0; i < places.size() && source.empty(); i++) {
        quijote::Params q;
        const std::string file = places[i] + "/Cosmo_params.dat";
        if (!quijote::read_params(file, q)) continue;
        if (std::abs(q.omega_m - h.om) < 2e-3 && std::abs(q.h - h.h) < 2e-3) p = q, source = "Cosmo_params.dat";
        else say("  " + file + " does not agree with the files (Omega_m " + num(q.omega_m) + " and " + num(h.om) + ", h " + num(q.h) + " and " +
                 num(h.h) + "): not used");
        break;
    }
    if (source.empty() && set && !set->varies) {
        p = set->p, source = "the set's";
        const bool separate = std::string(set->name).rfind("DC_", 0) == 0;
        if (std::abs(p.omega_m - h.om) > 2e-3 || std::abs(p.h - h.h) > 2e-3)
            say("  the files' Omega_m " + num(h.om) + " and h " + num(h.h) + " are not " + set->name + "'s (" + num(p.omega_m) + ", " + num(p.h) +
                "): the files' are taken" + (separate ? ", as a separate universe has its own; Omega_b goes with Omega_m, n_s and sigma_8 are the parent's" : ""));
        if (separate) p.omega_b *= h.om / p.omega_m;       // the same matter, baryons and all, in units of another critical density
    }
    if (source.empty() && !noted.empty()) p = had, source = noted;
    p.omega_m = h.om, p.h = h.h;
    bool given = false;
    for (const auto what : {&quijote::Params::omega_b, &quijote::Params::n_s, &quijote::Params::sigma8, &quijote::Params::w})
        if (o.p.*what != 0) p.*what = o.p.*what, given = true;
    if (given && source.find(kGiven) == std::string::npos) source += (source.empty() ? "" : ", ") + std::string(kGiven);
    return p;
}

int convert_run(Run r, const Options& o) {
    if (!o.cosmology.empty()) r.cosmology = o.cosmology;
    if (!o.realization.empty()) r.realization = o.realization;
    const quijote::Set* set = quijote::find_set(r.cosmology);
    if (!set && o.cosmology.empty())
        stop("cannot tell which Quijote simulation " + r.folder + " is: the folder above it is named '" + r.cosmology +
             "', not after a set (fiducial, Om_p, latin_hypercube, ...). Say it with --cosmology (and --realization)");
    const std::string sim = quijote::sim_name(r.cosmology, r.realization), root = py_path(o.out + "/Quijote/" + sim);
    say(sim + "  (" + r.folder + ")");
    if (r.snaps.empty()) stop(r.folder + " holds initial conditions but no snapshot (snapdir_004/snap_004.*)");

    std::vector<Snapshot> snaps;
    for (const auto& [own, files] : r.snaps)
        if (o.snaps.empty() || std::find(o.snaps.begin(), o.snaps.end(), own) != o.snaps.end()) snaps.push_back(whole(files, own));
    for (const int s : o.snaps)
        if (!r.snaps.count(s)) stop("snapshot " + snap3(s) + " is not in " + r.folder);
    std::sort(snaps.begin(), snaps.end(), [](const auto& a, const auto& b) { return a.head.a < b.head.a; });
    const Head& h = snaps.back().head;
    const auto noted = read_json_file(root + "/quijote.json");
    const json::object before = noted && noted->is_object() ? noted->as_object() : json::object();
    std::string source;
    const quijote::Params p = params_of(r, o, set, h, before, source);
    say("  " + std::to_string(h.total) + " particles of " + num(h.mass / h.h * 1e10, 3) + " Msun in a box of " + num(h.box / h.h / 1e3, 6) +
        " Mpc (" + num(h.box / 1e3, 6) + " Mpc/h); Omega_m " + num(h.om) + ", h " + num(h.h) +
        (source.empty() ? "; Omega_b, n_s and sigma_8 not known: the theory curves use Planck 2015's (--omega-b, --n-s, --sigma8)"
                        : ", Omega_b " + num(p.omega_b) + ", n_s " + num(p.n_s) + ", sigma_8 " + num(p.sigma8) + (p.w != -1 ? ", w " + num(p.w) : "") + " (" + source + ")"));
    if (h.others) say("  " + std::to_string(h.others) + " particles of other types (neutrinos) are left out" + (o.delete_source ? ", and go with the download (--delete-source)" : ""));

    // the numbers the snapshots get
    std::map<int, const Snapshot*> as;
    for (const auto& s : snaps) {
        const auto [n, z] = quijote::tng_snapshot(s.head.z);
        const int to = o.keep_numbers ? s.own : n;
        if (!o.keep_numbers && std::abs(std::log((1 + z) / (1 + std::max(0.0, s.head.z)))) > 0.03)
            stop("snapshot " + snap3(s.own) + " (z = " + num(s.head.z, 4) + ") is near none of TNG's snapshots: convert it with --keep-numbers");
        if (const auto [it, fresh] = as.emplace(to, &s); !fresh)
            stop("snapshots " + snap3(it->second->own) + " and " + snap3(s.own) + " are both nearest to TNG's " + snap3(to) +
                 ": choose one with --snapshots, or use --keep-numbers");
    }
    for (const auto& [n, s] : as)
        say("  snapshot " + snap3(s->own) + " (z = " + num(s->head.z < 1e-4 ? 0 : s->head.z, 3) + ") -> " + root + "/snapdir_" + snap3(n) + "/combined_" + snap3(n) + ".hdf5");
    if (o.dry) return 0;

    // the files that are there already: this download's own, or something the user has to decide on
    const auto file_of = [&](int n) { return root + "/snapdir_" + snap3(n) + "/combined_" + snap3(n) + ".hdf5"; };
    const std::string ics = root + "/combined_ics.hdf5";
    std::map<int, bool> there;
    for (const auto& [n, s] : as) {
        there[n] = fs::exists(file_of(n)) && !o.force;
        if (const std::string why = there[n] ? not_of(file_of(n), *s) : ""; !why.empty())
            stop(file_of(n) + " is there already and was not made from this download: " + why + ". Nothing was changed. --force writes it "
                 "again; --out names another folder of simulations");
    }

    fs::create_directories(root);
    std::vector<std::string> read;                   // the downloads whose particles are now in Lamina's files
    for (const auto& [n, s] : as) {
        const std::string file = file_of(n);
        if (there[n]) {
            say("  " + file + " is there already, made from this download (--force writes it again)");
        } else {
            fs::create_directories(fs::path(file).parent_path());
            convert(*s, file, p, p.w, false);
            say("  wrote " + file);
        }
        read.insert(read.end(), s->files.begin(), s->files.end());
    }

    // the initial positions, and the IDs' order (from the earliest file there is, where the particles are nearest their places)
    int earliest = as.begin()->first;
    for (const auto& [n, s] : as)
        if (s->head.a < as.at(earliest)->head.a) earliest = n;
    const std::string early = file_of(earliest);
    const double a = as.at(earliest)->head.a;
    std::string ics_from = before.contains("initial_positions") ? json_str(before.at("initial_positions")) : "", why;
    const auto lat = find_lattice(early, why);
    std::optional<Lattice> start = lat;              // the grid of combined_ics.hdf5, when this run writes it
    if (lat)
        say("  the IDs number the initial " + std::to_string(lat->n) + "^3 grid " + order_text(*lat) + "; the particles are " + num(lat->rms, 3) + " Mpc from their places at z = " +
            num(std::max(0.0, as.at(earliest)->head.z), 3) + ", their velocities " + num(lat->velocity, 2) + " of linear theory's");
    else say("  " + why);
    // (files in km/s give sqrt(a) here. At low redshift that is too near 1, and the velocities no longer linear theory's)
    if (lat && a < 0.6 && lat->velocity > 0 && std::abs(std::log(lat->velocity / std::sqrt(a))) < std::abs(std::log(lat->velocity)))
        say("  WARNING: the velocities look like km/s, not Gadget's km/s over sqrt(a), which Lamina takes them for: they would come out "
            "too small at z > 0. Please check the files");
    const auto fits = [&](const std::string& file) { must_match(early, file); };
    const bool has_ics = fs::exists(ics), only_copy = has_ics && o.force && !o.lattice_ics && r.ics.empty() && ics_from == "downloaded";
    if (has_ics && (!o.force || only_copy)) {
        try {
            fits(ics);
        } catch (const std::exception& e) {
            stop(std::string(e.what()) + ". It was there already: " + (only_copy ? "--lattice-ics" : "--force") + " writes it again");
        }
        say("  " + ics + " is there already" + (only_copy ? ", from downloaded initial conditions that are no longer there: kept (--force --lattice-ics replaces it "
            "by the initial grid)" : " (--force writes it again)"));
        start.reset();
        if (o.delete_source && !r.ics.empty() && ics_from == "downloaded")
            if (const Snapshot s = whole(r.ics, -1); not_of(ics, s).empty()) read.insert(read.end(), s.files.begin(), s.files.end());
    } else if (o.no_ics) {
        say("  no initial positions (--no-ics): PS-DTFE needs them, but for curved cells on --ps-lattice-ids");
    } else if (!r.ics.empty() && !o.lattice_ics) {
        const Snapshot s = whole(r.ics, -1);
        if (s.head.total != h.total || s.head.box != h.box) stop("the initial conditions in " + r.folder + "/ICs are of another box than the snapshots");
        convert(s, ics, p, p.w, true, fits);
        read.insert(read.end(), s.files.begin(), s.files.end());
        ics_from = "downloaded";
        std::string none;
        if (const auto l = find_lattice(ics, none)) start = l;
        say("  wrote " + ics + " (the downloaded initial conditions, z = " + num(s.head.z, 4) + ")");
    } else if (lat) {
        write_lattice_ics(ics, *lat, h, p, p.w);
        ics_from = "lattice";
        say("  wrote " + ics + " (the initial grid itself: " + (o.lattice_ics ? "--lattice-ics" : "there is no ICs folder, and none is needed") + ")");
    } else {
        stop("no initial positions: " + why + ". Download the run's ICs folder too and run this again");
    }

    json::object j = before;
    json::object by = j.contains("snapshots") && j.at("snapshots").is_object() ? j.at("snapshots").as_object() : json::object();
    for (const auto& [n, s] : as) by[snap3(n)] = json::object{{"quijote_snapshot", s->own}, {"redshift", s->head.z}, {"files", int64_t(s->files.size())}};
    j["simulation"] = "Quijote";
    j["set"] = r.cosmology;
    j["realization"] = r.realization;
    j["source"] = fs::weakly_canonical(r.folder).generic_string();
    j["box_mpc_h"] = h.box / 1e3;
    j["particles"] = h.total;
    j["parameters"] = json::object{{"omega_m", h.om}, {"omega_lambda", h.ol}, {"omega_b", p.omega_b}, {"h", h.h}, {"n_s", p.n_s}, {"sigma8", p.sigma8},
                                   {"sum_m_nu_ev", p.m_nu}, {"w", p.w}, {"from", source.empty() ? kUnknown : source}};
    j["snapshots"] = by;
    if (!ics_from.empty()) j["initial_positions"] = ics_from;
    if (!start && !before.contains("lattice")) start = lat;
    if (start) j["lattice"] = json::object{{"particles_a_side", start->n}, {"tiles_a_side", start->tiles}, {"axes_in_tile", axes(start->in)}, {"axes_of_tiles", axes(start->among)},
                                           {"lowest_id", start->first}, {"shift_cells", json::array{start->shift[0], start->shift[1], start->shift[2]}}};
    write_text_atomic(root + "/quijote.json", py_json_dumps(j, 2) + "\n");

    if (o.delete_source) {
        full_flush_path(root);
        std::string stayed;
        size_t gone = 0;
        for (const auto& f : read) {
            std::error_code ec;
            fs::remove(f, ec);
            if (ec) stayed += "\n    " + f;
            else ++gone;
        }
        say("  deleted " + (stayed.empty() ? "the " + std::to_string(gone) : std::to_string(gone) + " of the " + std::to_string(read.size())) + " downloaded files they were made from" +
            (stayed.empty() ? "" : "; these stayed (open in another program?), delete them by hand:" + stayed));
    }
    const std::string last = snap3(as.rbegin()->first);
    say("Next, with LAMINA_DATA_ROOT=" + quijote::shell_quoted(py_path(o.out)) + ":\n  ./lamina run ps -s " + sim + " " + last + "\n  ./lamina voids " +
        quijote::shell_quoted(root + "/snapdir_" + last + "/ps_output") + " --smooth-mpc " + num(std::max(6.0, std::ceil(2 * h.box / h.h / 1e3 / std::cbrt(double(h.total)))), 3) +
        (lat && lat->plain() ? "\n(curved cells: PS-DTFE --ps-elements quadratic --ps-lattice-ids --ps-lattice-tiles " + std::to_string(lat->tiles) + ")" : ""));
    return 0;
}

// ------------------------------------------------------------------ --list, --get
int list_sets() {
    char b[256];
    std::snprintf(b, sizeof b, "%-21s %6s %7s %6s %7s %7s %6s %6s  %s", "set", "side", "Om", "Ob", "h", "ns", "s8", "w", "runs; start; what differs");
    say(std::string("Quijote's sets (periodic boxes of 1000 Mpc/h; ") + quijote::kDocs + ")\n" + b);
    for (const auto& s : quijote::sets()) {
        auto cell = [&](double v, int digits) {
            char c[32];
            std::snprintf(c, sizeof c, "%.*f", digits, v);
            return s.varies && v == 0 ? std::string("-") : std::string(c);
        };
        std::snprintf(b, sizeof b, "%-21s %4d^3 %7s %6s %7s %7s %6s %6.2f  ", s.name, s.n, cell(s.p.omega_m, 4).c_str(), cell(s.p.omega_b, 3).c_str(),
                      cell(s.p.h, 4).c_str(), cell(s.p.n_s, 4).c_str(), cell(s.p.sigma8, 3).c_str(), s.p.w);
        std::string what = s.p.m_nu > 0 ? "Mnu " + num(s.p.m_nu) + " eV" : "";
        if (*s.about) what += (what.empty() ? "" : ", ") + std::string(s.about);
        say(std::string(b) + s.runs + "; " + s.ics + (what.empty() ? "" : "; " + what));
    }
    say("Snapshots: 000 z = 3, 001 z = 2, 002 z = 1, 003 z = 0.5, 004 z = 0.");
    return 0;
}

int get(const std::string& run, const Options& o, std::string into, bool ics, bool as_json) {
    const auto slash = run.find('/');
    const std::string cosmology = run.substr(0, slash), realization = slash == std::string::npos ? "0" : run.substr(slash + 1);
    if (!quijote::find_set(cosmology)) stop("Quijote has no set '" + cosmology + "' ('lamina quijote --list' names them)");
    if (realization.empty() || realization.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos)
        stop("give the run as set/number, e.g. fiducial/0");
    if (into.empty()) into = quijote::download_folder(o.out.empty() ? "/path/to/simulations" : o.out);
    const std::vector<int> snaps = o.snaps.empty() ? std::vector<int>{4} : o.snaps;
    const quijote::Download d = quijote::download(cosmology, realization, snaps, ics, py_path(into));
    if (as_json) {
        json::object j{{"url", d.url}, {"into", d.into}, {"gigabytes", d.gb}, {"collection", quijote::kCollection}};
        j["folders"] = json::array(d.folders.begin(), d.folders.end());
        j["commands"] = json::array(d.commands.begin(), d.commands.end());
        say(py_json_dumps(j));
        return 0;
    }
    std::string what;
    for (const auto& f : d.folders) what += "\n  " + f;
    if (!quijote::standard_snapshots(cosmology))
        what += "\n  the snapshots you want of /Snapshots/" + cosmology + "/" + realization + "/ (this set numbers them differently: look in the folder)";
    say("Quijote " + cosmology + "/" + realization + ", about " + num(d.gb, 2) + " GB (an estimate; the initial conditions (--with-ics) are not needed). On Globus:" + what +
        "\n\nIn a browser: sign in (Google, ORCID or your university), have Globus Connect Personal running on this computer\n"
        "(globus.org/globus-connect-personal; an external disk must be ticked under its Preferences > Access), open\n  " + d.url +
        "\nand transfer the folders into\n  " + quijote::globus_path(d.into));
    if (!d.folders.empty()) {
        std::string c;
        for (const auto& l : d.commands) c += "\n  " + l;
#ifdef _WIN32
        const char* where = ", in PowerShell";
#else
        const char* where = "";
#endif
        say(std::string("\nOr with Globus' own program") + where + " (pip install globus-cli, then once: globus login):" + c);
    }
    const char* root = std::getenv("LAMINA_DATA_ROOT");
    say("\nThen:\n  ./lamina quijote " + quijote::shell_quoted(d.into) + (o.out.empty() || (root && o.out == root) ? "" : " -o " + quijote::shell_quoted(py_path(o.out))));
    return 0;
}

std::vector<int> int_list(const std::string& text) {
    std::vector<int> out;
    std::string t = text;
    std::replace(t.begin(), t.end(), ',', ' ');
    std::istringstream in(t);
    for (std::string w; in >> w;) {
        if (w.size() > 4 || w.find_first_not_of("0123456789") != std::string::npos) stop("--snapshots takes Quijote's numbers, e.g. 2,4 ('" + w + "')");
        out.push_back(std::stoi(w));
    }
    return out;
}

}  // namespace

int run_quijote(int argc, char** argv) {
    Options o;
    std::vector<std::string> folders;
    std::string snaps, want, into;
    bool list = false, with_ics = false, as_json = false;
    po::options_description opts(
        "lamina quijote <downloaded folder> [...]     put downloaded Quijote boxes into Lamina's layout\n"
        "lamina quijote --get fiducial/0              what to download for a box, and how\n"
        "lamina quijote --list                        the sets and their cosmologies\n\n"
        "Quijote: 1000 Mpc/h boxes of 512^3 (1024^3, 256^3) particles, thousands of them, on Globus. A folder is a box's own "
        "(<set>/<number>, with snapdir_004/ in it) or one above several. Each snapshot becomes one h-free file, "
        "<data root>/Quijote/Quijote-<set>-<number>/snapdir_NNN/combined_NNN.hdf5, numbered as TNG's snapshot at that redshift (z = 0: "
        "099), beside combined_ics.hdf5, the initial positions PS-DTFE needs: from the ICs folder when it was downloaded, else "
        "the initial grid itself, from the particles' IDs.\n\nOptions");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&o.out), "the folder that holds your simulations (default: LAMINA_DATA_ROOT)")
        ("snapshots", po::value(&snaps), "Quijote's snapshot numbers, e.g. 2,4 (000 .. 004: z = 3, 2, 1, 0.5, 0; default: all there are, with --get 4)")
        ("cosmology", po::value(&o.cosmology), "the set's name, when the folder's own place does not say it")
        ("realization", po::value(&o.realization), "the box's number or name, likewise")
        ("keep-numbers", po::bool_switch(&o.keep_numbers), "keep Quijote's snapshot numbers (Lamina's figures then take 004 for TNG's z = 10)")
        ("lattice-ics", po::bool_switch(&o.lattice_ics), "the initial grid as the initial positions, also when there is an ICs folder")
        ("no-ics", po::bool_switch(&o.no_ics), "no combined_ics.hdf5")
        ("omega-b", po::value(&o.p.omega_b), "Omega_b, for the theory curves (default: the set's, or the box's own Cosmo_params.dat)")
        ("n-s", po::value(&o.p.n_s), "the spectral index, likewise")
        ("sigma8", po::value(&o.p.sigma8), "sigma_8, likewise")
        ("w0", po::value(&o.p.w), "the dark energy's w, likewise")
        ("force", po::bool_switch(&o.force), "write files that are there already again")
        ("delete-source", po::bool_switch(&o.delete_source), "delete the downloaded files once theirs are written and checked (a neutrino run's neutrinos with them)")
        ("dry-run", po::bool_switch(&o.dry), "say what would be written")
        ("get", po::value(&want), "print how to download this box, <set>/<number>")
        ("into", po::value(&into), "with --get: the folder to download into (default: <data root>/Quijote/download)")
        ("with-ics", po::bool_switch(&with_ics), "with --get: the initial conditions too")
        ("json", po::bool_switch(&as_json), "with --get: as JSON")
        ("list", po::bool_switch(&list), "the sets");
    po::options_description hidden;
    hidden.add_options()("folder", po::value(&folders));
    po::positional_options_description pos;
    pos.add("folder", -1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("quijote", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help") || (folders.empty() && want.empty() && !list)) {
        std::cout << opts << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    h5::quiet();
    if (o.out.empty())
        if (const char* env = std::getenv("LAMINA_DATA_ROOT")) o.out = env;
    try {
        o.snaps = int_list(snaps);
        if (list) return list_sets();
        if (!want.empty()) return get(want, o, into, with_ics, as_json);
        if (o.out.empty()) return std::cerr << "lamina quijote: set LAMINA_DATA_ROOT, or give -o, the folder that holds your simulations" << std::endl, 2;
        std::vector<Run> runs;
        for (const auto& f : folders) {
            if (!fs::is_directory(f)) stop("no folder " + f);
            const size_t had = runs.size();
            find_runs(f, 3, runs);
            if (runs.size() == had) stop("no Quijote box in " + f + ": a box's folder holds snapdir_004/snap_004.* (z = 0)");
        }
        if (runs.size() > 1 && !o.realization.empty()) stop("--realization names one box, and there are " + std::to_string(runs.size()));
        int failed = 0;
        for (const auto& r : runs) try {
                convert_run(r, o);
            } catch (const std::exception& e) {
                std::cerr << "lamina quijote: " << e.what() << "." << std::endl;
                failed++;
            }
        return failed ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "lamina quijote: " << e.what() << "." << std::endl;
        return 1;
    }
}

}  // namespace lamina
