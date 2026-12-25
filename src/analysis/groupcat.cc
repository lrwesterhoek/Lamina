#include "groupcat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

#include <gsl/gsl_eigen.h>
#include <hdf5.h>

#include "h5util.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

constexpr int kDM = 1;                              // PartType1, the only species of the -Dark runs
constexpr hsize_t kBlock = hsize_t(1) << 20;        // rows read at a time when a column is streamed

int64_t snap_number(const std::string& s) {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; })) return -1;
    return std::stoll(s);
}

std::string nnn(int64_t snap) {
    char b[32];
    std::snprintf(b, sizeof b, "%03lld", (long long)snap);
    return b;
}

// The files '<head>.K.hdf5' of a folder by K (cli._chunks); empty when none.
std::vector<fs::path> chunks(const fs::path& dir, const std::string& head) {
    std::vector<std::pair<int64_t, fs::path>> v;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (n.size() <= head.size() + 6 || n.rfind(head + ".", 0) != 0 || e.path().extension() != ".hdf5") continue;
        const int64_t k = snap_number(n.substr(head.size() + 1, n.size() - head.size() - 6));
        if (k >= 0) v.emplace_back(k, e.path());
    }
    std::sort(v.begin(), v.end());
    std::vector<fs::path> out;
    for (auto& x : v) out.push_back(x.second);
    return out;
}

h5::Id open_or_missing(const std::string& path) {
    try {
        return h5::open_file(path);
    } catch (const h5::Error& e) {
        throw DataMissing(std::string("cannot open ") + path + " (" + e.what() + ")");
    }
}

// A catalogue's files, the last few kept open (its columns are read a few rows at a time).
struct CatFiles {
    explicit CatFiles(const std::vector<std::string>& p) : paths(p) {}
    hid_t open(size_t k) {
        for (const auto& [at, id] : last)
            if (at == k) return id;
        h5::Id f = open_or_missing(paths[k]);
        if (last.size() >= 8) last.erase(last.begin());
        last.emplace_back(k, std::move(f));
        return last.back().second;
    }
    std::vector<std::string> paths;
    std::vector<std::pair<size_t, h5::Id>> last;
};

// One column of the catalogue, concatenated over its files as groupcat.load does (a file without the dataset adds no
// rows): component 'comp' of each row (0 for a 1D column).
class CatColumn {
public:
    CatColumn(CatFiles& files, const std::string& path, int comp) : files_(files), path_(path), comp_(comp) {}
    void count(size_t file, hid_t f) {
        if (rows_.size() <= file) rows_.resize(file + 1, 0);
        if (!h5::exists(f, path_) || !h5::is_dataset(f, path_)) return;
        const h5::Id d = h5::open_dataset(f, path_);
        const h5::Shape s = h5::shape_of(d);
        rows_[file] = int64_t(s.rows());
        width_ = std::max<int64_t>(width_, int64_t(s.row_elems()));
    }
    int64_t size() const {
        int64_t n = 0;
        for (int64_t r : rows_) n += r;
        return n;
    }
    // values [lo, lo + n) as int64, through 'sink(global index, value)' in order
    template <class Sink>
    void read(int64_t lo, int64_t n, Sink&& sink) const {
        int64_t base = 0;
        for (size_t k = 0; k < rows_.size() && n > 0; base += rows_[k], k++) {
            if (lo >= base + rows_[k]) continue;
            const int64_t a = lo - base, take = std::min(n, rows_[k] - a);
            const h5::Id d = h5::open_dataset(files_.open(k), path_);
            const int64_t w = int64_t(h5::shape_of(d).row_elems());
            if (comp_ >= w) throw std::runtime_error(files_.paths[k] + ": " + path_ + " has no component " + std::to_string(comp_));
            std::vector<int64_t> buf;
            for (int64_t q = 0; q < take; q += int64_t(kBlock)) {
                const int64_t m = std::min<int64_t>(int64_t(kBlock), take - q);
                buf.resize(size_t(m * w));
                h5::read_rows(d, hsize_t(a + q), hsize_t(m), H5T_NATIVE_INT64, buf.data());
                for (int64_t i = 0; i < m; i++) sink(base + a + q + i, buf[size_t(i * w + comp_)]);
            }
            lo += take;
            n -= take;
        }
    }
    int64_t at(int64_t i) const {
        int64_t v = 0;
        read(i, 1, [&](int64_t, int64_t x) { v = x; });
        return v;
    }

private:
    CatFiles& files_;
    std::string path_;
    int comp_ = 0;
    int64_t width_ = 1;
    std::vector<int64_t> rows_;
};

}  // namespace

// ------------------------------------------------------------------ the redshift table and the box
std::map<int64_t, double> redshift_table(const fs::path& root) {
    std::map<int64_t, double> anchors;
    std::vector<fs::path> groups, snapdirs;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(root, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (n.rfind("groups_", 0) == 0) groups.push_back(e.path());
        if (n.rfind("snapdir_", 0) == 0) snapdirs.push_back(e.path());
    }
    std::sort(groups.begin(), groups.end());
    std::sort(snapdirs.begin(), snapdirs.end());
    // a group catalogue's header counts when it has what groupcat.header reads (BoxSize, HubbleParam, Time too)
    auto header_z = [](const fs::path& p, double& z, bool groupcat = false) {
        try {
            const h5::Id file = h5::open_file(p.generic_string());
            const h5::Id h = h5::open_group(file, "Header");
            if (groupcat)
                for (const char* a : {"BoxSize", "HubbleParam", "Time"})
                    if (!h5::has_attr(h, a)) return false;
            z = h5::attr_doubles(h, "Redshift").at(0);
            return true;
        } catch (const std::exception&) {
            return false;
        }
    };
    for (const fs::path& d : groups) {
        const int64_t s = snap_number(d.filename().generic_string().substr(7));
        if (s < 0) continue;
        const std::vector<std::string> files = groupcat_files(root, s);
        double z;
        if (!files.empty() && header_z(files[0], z, true)) anchors[s] = z;
    }
    for (const fs::path& d : snapdirs) {
        const int64_t s = snap_number(d.filename().generic_string().substr(8));
        if (s < 0 || anchors.count(s)) continue;
        std::vector<std::string> names;
        for (const auto& e : fs::directory_iterator(d, ec)) names.push_back(e.path().filename().generic_string());
        std::sort(names.begin(), names.end());
        const std::string raw = "snap_" + nnn(s) + ".", comb = "combined_" + nnn(s) + ".hdf5";
        std::vector<std::string> pick;
        for (const std::string& n : names)
            if (n.rfind(raw, 0) == 0 && n.size() > 5 && n.compare(n.size() - 5, 5, ".hdf5") == 0) pick.push_back(n);
        if (pick.empty())
            for (const std::string& n : names)
                if (n == comb) pick.push_back(n);
        double z;
        if (!pick.empty() && header_z(d / pick[0], z)) anchors[s] = z;
    }
    if (anchors.size() < 2) return anchors;
    std::vector<double> xs, loga;
    for (const auto& [s, z] : anchors) {
        xs.push_back(double(s));
        loga.push_back(std::log(1.0 / (1.0 + z)));
    }
    std::map<int64_t, double> out;
    const int64_t last = std::max<int64_t>(99, anchors.rbegin()->first);     // (a run past z = 0 has 100, 101, ...)
    for (int64_t s = anchors.begin()->first; s <= last; s++) {
        const double x = double(s);
        double la;
        if (x <= xs.front()) la = loga.front();      // np.interp: the end values outside
        else if (x >= xs.back()) la = loga.back();
        else {
            size_t j = size_t(std::upper_bound(xs.begin(), xs.end(), x) - xs.begin()) - 1;
            if (xs[j] == x) la = loga[j];
            else {
                const double slope = (loga[j + 1] - loga[j]) / (xs[j + 1] - xs[j]);
                la = slope * (x - xs[j]) + loga[j];
            }
        }
        out[s] = std::exp(-la) - 1.0;
    }
    return out;
}

double box_ckpc_h(const fs::path& root, const fs::path& snapdir, int64_t snap) {
    auto first = [](const fs::path& dir, const std::string& head, const std::string& tail) {
        std::vector<std::string> names;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            const std::string n = e.path().filename().generic_string();
            if (n.size() >= head.size() + tail.size() && n.rfind(head, 0) == 0 &&
                n.compare(n.size() - tail.size(), tail.size(), tail) == 0)
                names.push_back(n);
        }
        std::sort(names.begin(), names.end());
        return names.empty() ? fs::path() : dir / names[0];
    };
    auto attr = [](const fs::path& p, const std::string& name) {
        const h5::Id file = h5::open_file(p.generic_string());
        const h5::Id h = h5::open_group(file, "Header");
        return h5::attr_doubles(h, name).at(0);
    };
    fs::path p = first(snapdir, "snap_" + nnn(snap) + ".", ".hdf5");
    if (!p.empty()) return attr(p, "BoxSize");
    p = first(root / ("groups_" + nnn(snap)), "fof_subhalo_tab_", ".hdf5");
    if (!p.empty()) return attr(p, "BoxSize");
    p = snapdir / ("combined_" + nnn(snap) + ".hdf5");
    std::error_code ec;
    if (fs::exists(p, ec)) return attr(p, "BoxSize") * attr(p, "HubbleParam");
    throw std::runtime_error("no header to read the box size of snapshot " + nnn(snap) + " from");
}

// ------------------------------------------------------------------ the group catalogue
std::vector<std::string> groupcat_files(const fs::path& root, int64_t snap) {
    const fs::path d = root / ("groups_" + nnn(snap));
    const fs::path combined = d / ("combined_fof_subhalo_tab_" + nnn(snap) + ".hdf5");
    std::error_code ec;
    if (fs::exists(combined, ec)) return {combined.generic_string()};
    std::vector<std::string> out;
    for (const fs::path& p : chunks(d, "fof_subhalo_tab_" + nnn(snap))) out.push_back(p.generic_string());
    return out;
}

GroupcatHeader groupcat_header(const fs::path& root, int64_t snap) {
    const std::vector<std::string> files = groupcat_files(root, snap);
    if (files.empty())
        throw DataMissing("no fof_subhalo_tab_" + nnn(snap) + ".*.hdf5 in " + (root / ("groups_" + nnn(snap))).generic_string());
    const h5::Id f = h5::open_file(files[0]);
    const h5::Id h = h5::open_group(f, "Header");
    GroupcatHeader g;
    g.redshift = h5::attr_doubles(h, "Redshift").at(0);
    g.hubble = h5::attr_doubles(h, "HubbleParam").at(0);
    g.box_ckpc_h = h5::attr_doubles(h, "BoxSize").at(0);
    if (h5::has_attr(h, "HFreeUnits")) g.box_ckpc_h *= h5::attr_doubles(h, "HFreeUnits").at(0);   // merged: h-free ckpc
    g.time = h5::attr_doubles(h, "Time").at(0);
    return g;
}

std::vector<std::pair<int64_t, int64_t>> satellite_particle_ranges(const fs::path& root, int64_t snap) {
    const std::vector<std::string> files = groupcat_files(root, snap);
    if (files.empty())
        throw DataMissing("no fof_subhalo_tab_" + nnn(snap) + ".*.hdf5 in " + (root / ("groups_" + nnn(snap))).generic_string());
    CatFiles cat(files);
    CatColumn glen(cat, "Group/GroupLenType", kDM), first(cat, "Group/GroupFirstSub", 0), nsub(cat, "Group/GroupNsubs", 0),
        slen(cat, "Subhalo/SubhaloLenType", kDM);
    for (size_t k = 0; k < files.size(); k++)
        for (CatColumn* c : {&glen, &first, &nsub, &slen}) c->count(k, cat.open(k));
    const int64_t ng = glen.size(), ns = slen.size();
    if (first.size() != ng || nsub.size() != ng)
        throw std::runtime_error("snapshot " + nnn(snap) + ": GroupFirstSub/GroupNsubs (" + std::to_string(first.size()) +
                                 ", " + std::to_string(nsub.size()) + " rows) do not match GroupLenType (" +
                                 std::to_string(ng) + ")");
    std::vector<int64_t> gl(static_cast<size_t>(ng)), f0(static_cast<size_t>(ng)), nn(static_cast<size_t>(ng)),
        sl(static_cast<size_t>(ns));
    glen.read(0, ng, [&](int64_t i, int64_t v) { gl[size_t(i)] = v; });
    first.read(0, ng, [&](int64_t i, int64_t v) { f0[size_t(i)] = v; });
    nsub.read(0, ng, [&](int64_t i, int64_t v) { nn[size_t(i)] = v; });
    slen.read(0, ns, [&](int64_t i, int64_t v) { sl[size_t(i)] = v; });
    std::vector<std::pair<int64_t, int64_t>> out;
    int64_t off = 0;
    for (int64_t g = 0; g < ng; off += gl[size_t(g)], g++) {
        if (nn[size_t(g)] < 2) continue;
        const int64_t a = f0[size_t(g)], b = a + nn[size_t(g)];
        if (a < 0 || b > ns)
            throw std::runtime_error("snapshot " + nnn(snap) + ": group " + std::to_string(g) + "'s subhalos [" +
                                     std::to_string(a) + ", " + std::to_string(b) + ") are not in the catalogue (" +
                                     std::to_string(ns) + " subhalos)");
        int64_t all = 0;
        for (int64_t q = a; q < b; q++) all += sl[size_t(q)];
        if (all > gl[size_t(g)])
            throw std::runtime_error("snapshot " + nnn(snap) + ": group " + std::to_string(g) + "'s subhalos hold " +
                                     std::to_string(all) + " particles, more than its " + std::to_string(gl[size_t(g)]));
        if (all > sl[size_t(a)]) out.emplace_back(off + sl[size_t(a)], off + all);
    }
    return out;
}

std::vector<std::pair<int64_t, int64_t>> subhalo_particle_ranges(const fs::path& root, int64_t snap,
                                                                 const std::vector<int64_t>& sids,
                                                                 std::vector<std::pair<int64_t, int64_t>>* groups) {
    const std::vector<std::string> files = groupcat_files(root, snap);
    if (files.empty())
        throw DataMissing("no fof_subhalo_tab_" + nnn(snap) + ".*.hdf5 in " + (root / ("groups_" + nnn(snap))).generic_string());
    CatFiles cat(files);
    CatColumn grnr(cat, "Subhalo/SubhaloGrNr", 0), slen(cat, "Subhalo/SubhaloLenType", kDM),
        glen(cat, "Group/GroupLenType", kDM), first(cat, "Group/GroupFirstSub", 0);
    for (size_t k = 0; k < files.size(); k++)
        for (CatColumn* c : {&grnr, &slen, &glen, &first}) c->count(k, cat.open(k));
    const int64_t n_sub = grnr.size(), n_len = slen.size(), n_group = glen.size(), n_first = first.size();
    // per subhalo: its group, the group's first subhalo (groupcat.subhalo_particle_range's check)
    std::vector<int64_t> g(sids.size()), f0(sids.size());
    std::set<int64_t> want;
    for (size_t i = 0; i < sids.size(); i++) {
        const int64_t s = sids[i];
        if (s < 0 || s >= n_sub || s >= n_len)
            throw std::runtime_error("snapshot " + nnn(snap) + ": subhalo " + std::to_string(s) +
                                     " is not in the group catalogue (" + std::to_string(n_sub) + " subhalos)");
        g[i] = grnr.at(s);
        if (g[i] < 0 || g[i] >= n_first || g[i] >= n_group)
            throw std::runtime_error("snapshot " + nnn(snap) + ": subhalo " + std::to_string(s) + "'s group " +
                                     std::to_string(g[i]) + " is not in the group catalogue (" +
                                     std::to_string(n_group) + " groups)");
        f0[i] = first.at(g[i]);
        if (!(0 <= f0[i] && f0[i] <= s))
            throw std::runtime_error("snap " + std::to_string(snap) + ": subhalo " + std::to_string(s) +
                                     " outside its group's contiguous range (GroupFirstSub=" + std::to_string(f0[i]) +
                                     ", GrNr=" + std::to_string(g[i]) +
                                     ") -- corrupt or incomplete group catalog download?");
        want.insert(g[i]);
    }
    // the groups' particle offsets: the running sum of the group lengths before each
    std::map<int64_t, int64_t> g_off, g_len;
    if (!want.empty()) {
        const int64_t last = *want.rbegin();
        int64_t run = 0;
        glen.read(0, last + 1, [&](int64_t i, int64_t v) {
            if (want.count(i)) {
                g_off[i] = run;
                g_len[i] = v;
            }
            run += v;
        });
    }
    if (groups) {
        groups->resize(sids.size());
        for (size_t i = 0; i < sids.size(); i++) (*groups)[i] = {g_off.at(g[i]), g_len.at(g[i])};
    }
    std::vector<std::pair<int64_t, int64_t>> out(sids.size());
    for (size_t i = 0; i < sids.size(); i++) {
        int64_t before = 0, len = 0;
        slen.read(f0[i], sids[i] - f0[i] + 1, [&](int64_t j, int64_t v) {
            if (j < sids[i]) before += v;
            else len = v;
        });
        out[i] = {g_off.at(g[i]) + before, len};
    }
    return out;
}

// ------------------------------------------------------------------ the snapshot's particles
SnapshotParticles::SnapshotParticles(const fs::path& snapdir, int64_t snap) {
    for (const fs::path& p : chunks(snapdir, "snap_" + nnn(snap))) files_.push_back(p.generic_string());
    if (files_.empty()) {
        const fs::path combined = snapdir / ("combined_" + nnn(snap) + ".hdf5");
        std::error_code ec;
        if (!fs::exists(combined, ec))
            throw DataMissing("no snap_" + nnn(snap) + ".*.hdf5 in " + snapdir.generic_string() +
                              " (download with download_snapshots.sh -c?)");
        files_.push_back(combined.generic_string());
        const h5::Id f = open_or_missing(combined.generic_string());
        h_rescale_ = h5::attr_doubles(h5::open_group(f, "Header"), "HubbleParam").at(0);
    }
    count_.assign(files_.size(), -1);
}

hid_t SnapshotParticles::open(size_t k) {
    if (last_ < 0 || last_at_ != k) {
        last_ = open_or_missing(files_[k]);
        last_at_ = k;
    }
    return last_;
}

int64_t SnapshotParticles::total() {
    int64_t n = 0;
    for (size_t k = 0; k < files_.size(); k++) {
        if (count_[k] < 0) {
            const hid_t f = open(k);
            count_[k] = h5::attr_ints(h5::open_group(f, "Header"), "NumPart_ThisFile").at(kDM);
        }
        n += count_[k];
    }
    return n;
}

void SnapshotParticles::read_field(const std::string& field, int what, int64_t offset, int64_t length, void* dst) {
    int64_t off = offset, remaining = length;
    const std::string dset = "PartType" + std::to_string(kDM) + "/" + field;
    const size_t row_bytes = what == 0 ? 3 * sizeof(double) : what == 1 ? 3 * sizeof(float) : sizeof(uint64_t);
    const hid_t type = what == 0 ? H5T_NATIVE_DOUBLE : what == 1 ? H5T_NATIVE_FLOAT : H5T_NATIVE_UINT64;
    unsigned char* out = static_cast<unsigned char*>(dst);
    for (size_t k = 0; k < files_.size() && remaining > 0; k++) {
        if (count_[k] >= 0 && off >= count_[k]) {
            off -= count_[k];
            continue;
        }
        const hid_t f = open(k);
        if (count_[k] < 0) count_[k] = h5::attr_ints(h5::open_group(f, "Header"), "NumPart_ThisFile").at(kDM);
        const int64_t n = count_[k];
        if (off >= n) {
            off -= n;
            continue;
        }
        const int64_t take = std::min(n - off, remaining);
        if (!h5::exists(f, dset)) throw DataMissing(files_[k] + " has no " + dset);
        const h5::Id d = h5::open_dataset(f, dset);
        h5::read_rows(d, hsize_t(off), hsize_t(take), type, out);
        out += size_t(take) * row_bytes;
        remaining -= take;
        off = 0;
    }
    if (remaining)
        throw DataMissing("snapshot chunks ended " + std::to_string(remaining) + " particles early (incomplete download?)");
}

std::vector<float> SnapshotParticles::velocities(int64_t offset, int64_t length) {
    std::vector<float> v(size_t(std::max<int64_t>(length, 0)) * 3);
    if (length > 0) read_field("Velocities", 1, offset, length, v.data());
    return v;
}

std::vector<uint64_t> SnapshotParticles::ids(int64_t offset, int64_t length) {
    std::vector<uint64_t> v(size_t(std::max<int64_t>(length, 0)));
    if (length > 0) read_field("ParticleIDs", 2, offset, length, v.data());
    return v;
}

bool SnapshotParticles::stored_float32() {
    const std::string dset = "PartType" + std::to_string(kDM) + "/Coordinates";
    for (size_t k = 0; k < files_.size(); k++) {
        const hid_t f = open(k);
        if (!h5::exists(f, dset)) continue;          // (a file without dark matter; read_field names one that should have it)
        const h5::Id t = h5::type_of(h5::open_dataset(f, dset));
        return h5::is_float(t) && h5::type_size(t) <= 4;
    }
    return false;
}

SnapshotParticles::Stored SnapshotParticles::stored_coordinates(int64_t offset, int64_t length) {
    Stored s;
    if (length <= 0) return s;
    if (f32_ < 0) f32_ = stored_float32();
    if (f32_) {
        s.f.resize(size_t(3 * length));
        read_field("Coordinates", 1, offset, length, s.f.data());
    } else {
        s.d.resize(size_t(3 * length));
        read_field("Coordinates", 0, offset, length, s.d.data());
    }
    return s;
}

std::vector<double> SnapshotParticles::coordinates(int64_t offset, int64_t length, int64_t max_particles) {
    std::vector<double> xyz;
    if (length <= 0) return xyz;
    xyz.resize(size_t(3 * length));
    read_field("Coordinates", 0, offset, length, xyz.data());
    for (double& x : xyz) x *= h_rescale_;
    const int64_t m = length;
    if (m > max_particles) {
        const int64_t step = m / max_particles + 1;
        std::vector<double> sub;
        sub.reserve(size_t(3 * (m / step + 1)));
        for (int64_t i = 0; i < m; i += step)
            for (int a = 0; a < 3; a++) sub.push_back(xyz[size_t(3 * i + a)]);
        xyz.swap(sub);
    }
    return xyz;
}

// ------------------------------------------------------------------ the shape
HaloShape shape_from_coords(const std::vector<double>& coords, const double center[3], double box) {
    std::vector<double> d(coords.size() / 3 * 3);
    for (size_t i = 0; i < d.size(); i++) {
        d[i] = coords[i] - center[i % 3];
        d[i] -= box * std::nearbyint(d[i] / box);           // np.rint: ties to even
    }
    return shape_from_offsets(d);
}

HaloShape shape_from_offsets(const std::vector<double>& offsets) {
    const size_t m = offsets.size() / 3;
    double t[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (size_t i = 0; i < m; i++) {
        const double* d = &offsets[3 * i];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) t[a][b] += d[a] * d[b];   // numpy's mean over axis 0: one row after another
    }
    gsl_matrix* mat = gsl_matrix_alloc(3, 3);
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) gsl_matrix_set(mat, size_t(a), size_t(b), t[a][b] / double(m));
    gsl_vector* lam = gsl_vector_alloc(3);
    gsl_matrix* vec = gsl_matrix_alloc(3, 3);
    gsl_eigen_symmv_workspace* w = gsl_eigen_symmv_alloc(3);
    gsl_eigen_symmv(mat, lam, vec, w);
    gsl_eigen_symmv_free(w);
    gsl_eigen_symmv_sort(lam, vec, GSL_EIGEN_SORT_VAL_ASC);
    double ev[3];
    for (int k = 0; k < 3; k++) {
        const double e = gsl_vector_get(lam, size_t(k));
        ev[k] = std::isnan(e) ? e : std::max(e, 0.0);      // np.clip(evals, 0, None)
    }
    HaloShape s;
    s.c = std::sqrt(ev[0]);
    s.b = std::sqrt(ev[1]);
    s.a = std::sqrt(ev[2]);
    for (int r = 0; r < 3; r++) {                           // rows: major, intermediate, minor
        auto& v = s.axes[size_t(r)];
        for (int a = 0; a < 3; a++) v[size_t(a)] = gsl_matrix_get(vec, size_t(a), size_t(2 - r));
        size_t k = 0;                                       // np.argmax(np.abs(v)): the first largest
        for (size_t a = 1; a < 3; a++)
            if (std::fabs(v[a]) > std::fabs(v[k])) k = a;
        if (v[k] < 0)
            for (double& x : v) x = -x;
    }
    gsl_matrix_free(mat);
    gsl_matrix_free(vec);
    gsl_vector_free(lam);
    const double nan = std::nan("");
    s.triaxiality = s.a > s.c ? (s.a * s.a - s.b * s.b) / (s.a * s.a - s.c * s.c) : nan;
    s.b_over_a = s.a > 0 ? s.b / s.a : nan;
    s.c_over_a = s.a > 0 ? s.c / s.a : nan;
    return s;
}

}  // namespace lamina
