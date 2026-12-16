// lamina halos: the numbers plot_halo_tracking.py drew -- (sub)halos followed back along their SubLink main-progenitor
// branch from --start-snap: their size (mass, half-mass radius, R200c of a FoF central), the shape and orientation of
// their member particles where the group catalogue and the snapshot chunks are on disk (the mass tensor, its axis
// ratios, triaxiality and the major axis against the latest snapshot's), the spin direction against the latest, the
// mergers onto the branch (a secondary progenitor's largest past mass against the branch's mass at that snapshot,
// Rodriguez-Gomez et al. 2015) and the field environment at the halo from each snapshot's DTFE / PS-DTFE grids
// (rho / rho_bar trilinear, the T-web and V-web class at the nearest grid point; the mean flow's V-web for PS grids
// unless --ps-gradient stored).
//
// The arithmetic is the Python's (dtfelib.trees, groupcat, environment): float32 tree columns stay float32 as numpy kept
// them, the mass tensor is summed particle by particle, the density divided by its own float32 mean. The eigenvectors
// come from GSL instead of LAPACK (agreement to rounding).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli.h"
#include "fieldset.h"
#include "groupcat.h"
#include "h5util.h"
#include "meanfield.h"
#include "numpy_ops.h"
#include "shells.h"
#include "spectral.h"
#include "sublink.h"
#include "table_io.h"
#include "tools.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;

constexpr const char* kFormat = "lamina-halo-track-1";
constexpr int64_t kMinShapeParticles = 50;        // too few particles for a meaningful tensor below this

void say(const std::string& s) { std::cerr << s << std::endl; }

std::string pylist(const std::vector<int64_t>& v, size_t limit = size_t(-1)) {
    std::string s = "[";
    for (size_t i = 0; i < v.size() && i < limit; i++) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "]";
}

std::vector<int64_t> sorted_unique(std::vector<int64_t> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// fields.unit_cos: |cos| of the angle between v and w, NaN when either has no length; float32 vectors in float32 (as
// numpy's float32 dot and norm), else double.
double unit_cos(const double* v, const double* w, bool f32) {
    if (f32) {
        float vv = 0, ww = 0, vw = 0;
        for (int a = 0; a < 3; a++) {
            vv += float(v[a]) * float(v[a]);
            ww += float(w[a]) * float(w[a]);
            vw += float(v[a]) * float(w[a]);
        }
        const float n = std::sqrt(vv) * std::sqrt(ww);
        return n > 0 ? std::fabs(double(vw / n)) : std::nan("");
    }
    double vv = 0, ww = 0, vw = 0;
    for (int a = 0; a < 3; a++) {
        vv += v[a] * v[a];
        ww += w[a] * w[a];
        vw += v[a] * w[a];
    }
    const double n = std::sqrt(vv) * std::sqrt(ww);
    return n > 0 ? std::fabs(vw / n) : std::nan("");
}

// ------------------------------------------------------------------ one tracked halo
struct Track {
    int64_t subfind0 = -1;
    std::vector<int64_t> snap, subfind_id;
    std::vector<uint8_t> central, shape_missing;
    std::vector<double> redshift, mass, r_half, r200c;      // float32 values where the tree columns are float32
    bool mass32 = false, r_half32 = false, r200c32 = false;
    std::vector<double> b_over_a, c_over_a, triax, major_cos, spin_cos;
    std::vector<std::array<double, 3>> pos, spin, axis0;
    bool spin32 = false;
    std::vector<uint8_t> shape_done, has_shape;   // a shape measured; its axes all finite
    std::vector<std::string> lines;               // what is said about it, in the Python's order
    // mergers onto the branch, late to early
    std::vector<int64_t> m_snap, m_sec_subfind;
    std::vector<double> m_redshift, m_ratio, m_sec_mass, m_main_mass;
    std::vector<double> env_density, env_tweb, env_vweb;
};

// The main progenitor branch from 'start' within the rows R (TreeSet._main_branch_rows); false when it leaves them.
bool branch_rows(const SubLinkTrees::Rows& R, int64_t start, std::vector<int64_t>& out) {
    const auto& sid = R.at("SubhaloID").i;
    const auto& fp = R.at("FirstProgenitorID").i;
    out.assign(1, start);
    int64_t r = start;
    for (int64_t hop = 0;; hop++) {
        if (!R.holds(r) || hop > R.n) return false;
        const int64_t p = fp[size_t(r - R.lo)];
        if (p == -1) return true;
        r = r + (p - sid[size_t(r - R.lo)]);
        out.push_back(r);
    }
}

// TreeSet.mergers_along_branch(ratio_at='maxpast') within the rows R; false when a link leaves them.
bool mergers(const SubLinkTrees::Rows& R, int64_t row, double min_ratio, const std::map<int64_t, double>& ztab, Track& t) {
    const auto& sid = R.at("SubhaloID").i;
    const auto& fprog = R.at("FirstProgenitorID").i;
    const auto& nprog = R.at("NextProgenitorID").i;
    const auto& snapn = R.at("SnapNum").i;
    const auto& subf = R.at("SubfindID").i;
    const auto& mass = R.at("SubhaloMass").f;
    auto at = [&](int64_t r) { return size_t(r - R.lo); };
    std::vector<int64_t> main_rows, sec_rows;
    if (!branch_rows(R, row, main_rows)) return false;
    std::map<int64_t, double> main_mass_at;
    for (int64_t r : main_rows) main_mass_at[snapn[at(r)]] = mass[at(r)];
    Track ev;
    int64_t r = row;
    for (int64_t hop = 0;; hop++) {
        if (hop > R.n) return false;
        const int64_t p = fprog[at(r)];
        if (p == -1) break;
        const int64_t pr = r + (p - sid[at(r)]);
        if (!R.holds(pr)) return false;
        int64_t s = nprog[at(pr)];
        for (int64_t k = 0; s != -1; k++) {
            const int64_t srow = r + (s - sid[at(r)]);
            if (!R.holds(srow) || k > R.n) return false;
            if (!branch_rows(R, srow, sec_rows)) return false;
            size_t best = 0;                              // np.argmax: the first NaN, else the first largest
            for (size_t q = 0; q < sec_rows.size(); q++) {
                const double m = mass[at(sec_rows[q])];
                if (std::isnan(m)) {
                    best = q;
                    break;
                }
                if (m > mass[at(sec_rows[best])]) best = q;
            }
            const double m_sec = mass[at(sec_rows[best])];
            const int64_t s_peak = snapn[at(sec_rows[best])];
            const auto it = main_mass_at.find(s_peak);
            const double m_main = it != main_mass_at.end() ? it->second : mass[at(pr)];
            const double ratio = m_main > 0 ? m_sec / m_main : std::nan("");
            if (std::isfinite(ratio) && ratio >= min_ratio) {
                const int64_t sn = snapn[at(r)];          // the merger completes at the descendant's snapshot
                ev.m_snap.push_back(sn);
                const auto z = ztab.find(sn);
                ev.m_redshift.push_back(z != ztab.end() ? z->second : std::nan(""));
                ev.m_ratio.push_back(ratio);
                ev.m_sec_mass.push_back(m_sec);
                ev.m_main_mass.push_back(m_main);
                ev.m_sec_subfind.push_back(subf[at(srow)]);
            }
            s = nprog[at(srow)];
        }
        r = pr;
    }
    t.m_snap = std::move(ev.m_snap);
    t.m_redshift = std::move(ev.m_redshift);
    t.m_ratio = std::move(ev.m_ratio);
    t.m_sec_mass = std::move(ev.m_sec_mass);
    t.m_main_mass = std::move(ev.m_main_mass);
    t.m_sec_subfind = std::move(ev.m_sec_subfind);
    return true;
}

// ------------------------------------------------------------------ the environment
// A grid file mapped read-only, holding n^3 values of 4 or 8 bytes (np.fromfile's check: a size that is not is no grid).
class MappedGrid {
public:
    MappedGrid(const std::string& path, int64_t n, int bytes) : n_(n), bytes_(bytes) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw DataMissing("cannot read " + path);
        struct stat st;
        if (::fstat(fd, &st) != 0 || uint64_t(st.st_size) != uint64_t(n) * uint64_t(n) * uint64_t(n) * uint64_t(bytes)) {
            ::close(fd);
            throw DataMissing(path + ": not a " + std::to_string(n) + "^3 grid");
        }
        size_ = size_t(st.st_size);
        map_ = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (map_ == MAP_FAILED) {
            map_ = nullptr;
            throw DataMissing("cannot map " + path);
        }
    }
    ~MappedGrid() {
        if (map_) ::munmap(map_, size_);
    }
    MappedGrid(const MappedGrid&) = delete;
    MappedGrid& operator=(const MappedGrid&) = delete;
    int64_t n() const { return n_; }
    int bytes() const { return bytes_; }
    const float* f32() const { return static_cast<const float*>(map_); }
    const double* f64() const { return static_cast<const double*>(map_); }
    double at(int64_t i) const { return bytes_ == 8 ? f64()[i] : double(f32()[i]); }

private:
    int64_t n_ = 0;
    int bytes_ = 4;
    void* map_ = nullptr;
    size_t size_ = 0;
};

// A periodic n^3 view for sample_periodic: value(flat index).
template <class F>
struct GridView {
    int dim = 3;
    int64_t n = 0;
    F value;
    int64_t extent(int) const { return n; }
    double operator()(int64_t x, int64_t y, int64_t z) const { return value((x * n + y) * n + z); }
};
template <class F>
GridView<F> view(int64_t n, F f) {
    return GridView<F>{3, n, f};
}

// environment.sample_grid(mode='ngp') at one fractional position: the flat index of the nearest cell.
int64_t ngp_index(const double* f, int64_t n) {
    int64_t idx[3];
    for (int a = 0; a < 3; a++) idx[a] = py_mod(int64_t(std::floor(np_mod(f[a], 1.0) * double(n))), n);
    return (idx[0] * n + idx[1]) * n + idx[2];
}

struct EnvOptions {
    std::string method = "auto", prefix;
    bool averaged = true, mean_field = true;
};

// environment.sample_fields_at(sim, snap, pos, ('density', 'tweb', 'vweb')) for the positions 'frac' (box fractions): false
// when the snapshot has no grid set, box or grid size (the Python's FileNotFoundError / ValueError: the snapshot is
// skipped); a field it lacks stays NaN.
bool sample_environment(const std::string& snapdir, const fs::path& sim_root, int64_t snap,
                        const std::vector<std::array<double, 3>>& pos, const EnvOptions& eo,
                        std::array<std::vector<double>, 3>& out) {
    std::unique_ptr<FieldSet> fs_;
    std::vector<std::array<double, 3>> frac(pos.size());
    int64_t n = 0;
    try {
        fs_ = std::make_unique<FieldSet>(snapdir, eo.method, eo.averaged, eo.prefix);
        const double box = box_ckpc_h(sim_root, snapdir, snap);
        for (size_t k = 0; k < pos.size(); k++)
            for (int a = 0; a < 3; a++) frac[k][size_t(a)] = pos[k][size_t(a)] / box;
        n = fs_->grid_n();
    } catch (const std::exception&) {
        return false;
    }
    const FieldSet& fs = *fs_;
    const size_t m = pos.size();
    std::array<std::vector<double>, 3> got;
    for (auto& v : got) v.assign(m, std::nan(""));
    try {
        if (fs.has("density")) {               // rho / rho_bar through the grid's own mean (mass conservation)
            const MappedGrid g(fs.field_path("density"), n, fs.dtype_bytes("density"));
            const int64_t cells = n * n * n;
            if (g.bytes() == 4) {
                const float* p = g.f32();
                const float m32 = float(double(pairwise_sum<float, float>(p, cells)) / double(cells));
                const bool div = double(m32) > 0;
                const auto gv = view(n, [&](int64_t i) { return div ? double(p[i] / m32) : double(p[i]); });
                for (size_t k = 0; k < m; k++) got[0][k] = sample_periodic(gv, frac[k].data());
            } else {
                const double* p = g.f64();
                const double mean = pairwise_sum<double, double>(p, cells) / double(cells);
                const bool div = mean > 0;
                const auto gv = view(n, [&](int64_t i) { return div ? p[i] / mean : p[i]; });
                for (size_t k = 0; k < m; k++) got[0][k] = sample_periodic(gv, frac[k].data());
            }
        }
        if (fs.has("tweb")) {
            const MappedGrid g(fs.field_path("tweb"), n, fs.dtype_bytes("tweb"));
            for (size_t k = 0; k < m; k++) got[1][k] = g.at(ngp_index(frac[k].data(), n));
        }
    } catch (const std::exception&) {   // a grid that is no n^3 grid (the Python's ValueError)
        return false;
    }
    // the V-web: the mean flow's for PS grids without the face gradient (derived from the velocity grid, as
    // FieldSet.load('vweb', mean_field=True)), else the stored one
    const bool derive = eo.mean_field && fs.method == "ps" && !fs.face_gradient();
    if (derive ? fs.has("velocity") : fs.has("vweb")) {
        if (derive) {
            const double a = 1.0 / (1.0 + fs.meta.redshift);
            const double lambda_th = run_lambda_th((fs::path(fs.snapdir) / (fs.prefix + "runlog")).string());
            fftw_threads(omp_get_max_threads());
            const std::vector<float> web = mean_field_vweb(fs.field_path("velocity"), n, fs.meta.box_mpc,
                                                           fs.dtype_bytes("velocity"), a, fs.meta.hubble_h, lambda_th);
            for (size_t k = 0; k < m; k++) got[2][k] = double(web[size_t(ngp_index(frac[k].data(), n))]);
        } else {
            try {
                const MappedGrid g(fs.field_path("vweb"), n, fs.dtype_bytes("vweb"));
                for (size_t k = 0; k < m; k++) got[2][k] = g.at(ngp_index(frac[k].data(), n));
            } catch (const std::exception&) {
                return false;
            }
        }
    }
    out = std::move(got);
    return true;
}

// The hubble parameter and box (ckpc/h) of the run: the start snapshot's group catalogue header, else the first raw
// (else merged) snapshot file of any snapshot folder (plot_halo_tracking.main's fallback).
std::pair<double, double> run_header(const fs::path& root, int64_t snap, const std::string& sim) {
    try {
        const GroupcatHeader h = groupcat_header(root, snap);
        return {h.hubble, h.box_ckpc_h};
    } catch (const DataMissing&) {
    }
    std::vector<std::pair<std::string, std::string>> raw, comb;
    std::error_code ec;
    for (const auto& d : fs::directory_iterator(root, ec)) {
        const std::string dn = d.path().filename().string();
        if (dn.rfind("snapdir_", 0) != 0 || !d.is_directory(ec)) continue;
        for (const auto& e : fs::directory_iterator(d.path(), ec)) {
            const std::string n = e.path().filename().string();
            if (n.size() < 5 || n.compare(n.size() - 5, 5, ".hdf5") != 0) continue;
            if (n.rfind("snap_", 0) == 0) raw.emplace_back(dn, n);
            else if (n.rfind("combined_", 0) == 0) comb.emplace_back(dn, n);
        }
    }
    std::sort(raw.begin(), raw.end());
    std::sort(comb.begin(), comb.end());
    const auto& pick = raw.empty() ? comb : raw;
    if (pick.empty())
        throw std::runtime_error("no header source (groupcat or snapshot) found for " + sim +
                                 "; download groupcats first: ./scripts/download_snapshots.sh -c -s " + sim);
    const fs::path p = root / pick[0].first / pick[0].second;
    const h5::Id f = h5::open_file(p.string());
    const h5::Id h = h5::open_group(f, "Header");
    const double hubble = h5::attr_doubles(h, "HubbleParam").at(0);
    double box = h5::attr_doubles(h, "BoxSize").at(0);
    if (pick[0].second.find("combined") != std::string::npos) box *= hubble;   // h-free ckpc -> ckpc/h
    return {hubble, box};
}

}  // namespace

int run_halos(int argc, char** argv) {
    std::string sim, data_root, out, method = "auto", prefix, gradient = "mean-field";
    int64_t start_snap = 99, n_halos = 5, max_particles = 2'000'000;
    std::vector<int64_t> subhalos;
    double min_ratio = 0.1;
    bool no_env = false, raw = false;
    int threads = 0;
    po::options_description opts(
        "lamina halos --sim SIM [--start-snap S] [--subhalos ID ...] -o TABLE.h5 [options]\n\n"
        "(Sub)halos followed back along their SubLink main-progenitor branch: size, shape and orientation, spin,\n"
        "mergers and field environment at every snapshot of the branch (plot_halo_tracking.py draws the table).\n"
        "Reads the simulation's merger trees, group catalogues, snapshot chunks and grids under the data root");
    opts.add_options()
        ("help,h", "this help")
        ("sim", po::value(&sim), "the simulation (default: LAMINA_SIM)")
        ("data-root", po::value(&data_root), "the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
        ("start-snap", po::value(&start_snap), "the snapshot the subhalos are chosen at and followed back from (default 99)")
        ("subhalos", po::value(&subhalos)->multitoken(), "SubfindIDs at --start-snap to track (default: the --n-halos most massive FoF centrals)")
        ("n-halos", po::value(&n_halos), "without --subhalos: track the N most massive centrals (default 5)")
        ("min-ratio", po::value(&min_ratio), "the smallest secondary/main mass ratio a merger counts with (default 0.1)")
        ("max-particles", po::value(&max_particles), "a shape from every k-th particle above this many (default 2000000)")
        ("no-environment", po::bool_switch(&no_env), "do not sample the grids")
        ("estimator", po::value(&method), "the grid set's estimator: auto (default), ps or dtfe")
        ("prefix", po::value(&prefix), "another grid set (its file prefix, e.g. ps_caustic)")
        ("raw", po::bool_switch(&raw), "the unaveraged grids")
        ("ps-gradient", po::value(&gradient), "PS grids' V-web: mean-field (default: the mean flow's) or stored")
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::variables_map vm;
    if (!cli_parse("halos", argc, argv, opts, po::positional_options_description(), vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (out.empty()) return say("lamina halos: give -o <table.h5> ('lamina halos --help')"), 2;
    if (method != "auto" && method != "ps" && method != "dtfe") return say("lamina halos: --estimator is auto, ps or dtfe"), 2;
    if (gradient != "mean-field" && gradient != "stored") return say("lamina halos: --ps-gradient is mean-field or stored"), 2;
    if (n_halos < 0 || max_particles < 1) return say("lamina halos: --n-halos and --max-particles must be positive"), 2;
    if (threads > 0) omp_set_num_threads(threads);
    if (!data_root.empty()) ::setenv("LAMINA_DATA_ROOT", data_root.c_str(), 1);
    h5::quiet();

    fs::path root;
    std::unique_ptr<SubLinkTrees> ts;
    std::string tree_dir;
    double hubble = 0, box_h = 0;
    std::map<int64_t, double> ztab;
    try {
        sim = require_sim(sim);
        root = sim_dir(sim);
        tree_dir = SubLinkTrees::find_dir(root.string());
        ts = std::make_unique<SubLinkTrees>(tree_dir);
        say(sim + ": " + std::to_string(ts->paths().size()) + " SubLink chunks in " + tree_dir);
        ztab = redshift_table(root);
        std::tie(hubble, box_h) = run_header(root, start_snap, sim);
        if (subhalos.empty()) subhalos = ts->subhalos_at(start_snap, n_halos);
    } catch (const std::exception& e) {
        say(std::string("lamina halos: ") + e.what());
        return 1;
    }
    say("tracking " + std::to_string(subhalos.size()) + " subhalo(s) at snap " + std::to_string(start_snap) + ": " +
        pylist(subhalos));

    // the branches
    const std::vector<std::string> walk_cols{"SubhaloID", "FirstProgenitorID", "NextProgenitorID", "SnapNum",
                                             "SubfindID", "SubhaloMass"};
    const std::vector<std::string> branch_cols{"SnapNum", "SubfindID", "SubhaloMass", "SubhaloPos", "SubhaloHalfmassRad",
                                               "SubhaloSpin", "Group_R_Crit200", "SubhaloID",
                                               "FirstSubhaloInFOFGroupID", "SubhaloGrNr"};
    std::vector<Track> tracks;
    std::vector<int64_t> not_found;
    std::vector<std::pair<int64_t, std::string>> lost;    // (position among the asked, line) of those not tracked
    try {
        std::vector<int64_t> raw_ids;
        for (int64_t s : subhalos) raw_ids.push_back(start_snap * kSubLinkRawFactor + s);
        const auto nodes = ts->find(raw_ids);
        const float h32 = float(hubble);
        std::set<int64_t> seen;
        for (int64_t sf0 : subhalos) {
            if (!seen.insert(sf0).second) continue;              // the script kept one track per SubfindID
            const auto it = nodes.find(start_snap * kSubLinkRawFactor + sf0);
            if (it == nodes.end()) {
                lost.emplace_back(int64_t(tracks.size()), "  ! 'subhalo (snap=" + std::to_string(start_snap) +
                                                               ", subfind=" + std::to_string(sf0) +
                                                               ") not in any SubLink tree of " + sim +
                                                               " (too few particles to be tracked?)'");
                not_found.push_back(sf0);
                continue;
            }
            const SubLinkTrees::Node node = it->second;
            const auto [lo, nrows] = ts->subtree_rows(node);
            SubLinkTrees::Rows W = ts->read_rows(node.chunk, lo, nrows, walk_cols);
            std::vector<int64_t> rows;
            Track t;
            t.subfind0 = sf0;
            if (!branch_rows(W, node.row, rows) || !mergers(W, node.row, min_ratio, ztab, t)) {
                // a link left the subtree LastProgenitorID gave: the whole chunk, as TreeSet reads it
                W = ts->read_rows(node.chunk, 0, ts->chunk_rows(node.chunk), walk_cols);
                if (!branch_rows(W, node.row, rows) || !mergers(W, node.row, min_ratio, ztab, t))
                    throw std::runtime_error("a SubLink link leaves its tree (subhalo " + std::to_string(sf0) + ")");
            }
            const auto [rmin, rmax] = std::minmax_element(rows.begin(), rows.end());
            SubLinkTrees::Rows B;
            try {
                B = ts->read_rows(node.chunk, *rmin, *rmax - *rmin + 1, branch_cols);
            } catch (const std::runtime_error& e) {
                lost.emplace_back(int64_t(tracks.size()), std::string("  ! ") + e.what());
                not_found.push_back(sf0);
                continue;
            }
            const auto& c_mass = B.at("SubhaloMass");
            const auto& c_rhalf = B.at("SubhaloHalfmassRad");
            const auto& c_r200 = B.at("Group_R_Crit200");
            const auto& c_spin = B.at("SubhaloSpin");
            const auto& c_pos = B.at("SubhaloPos");
            t.mass32 = c_mass.f32;
            t.r_half32 = c_rhalf.f32;
            t.r200c32 = c_r200.f32;
            t.spin32 = c_spin.f32;
            const double nan = std::nan("");
            for (int64_t r : rows) {
                const size_t k = size_t(r - B.lo);
                const int64_t sn = B.at("SnapNum").i[k];
                t.snap.push_back(sn);
                const auto z = ztab.find(sn);
                t.redshift.push_back(z != ztab.end() ? z->second : nan);
                t.subfind_id.push_back(B.at("SubfindID").i[k]);
                const bool cen = B.at("FirstSubhaloInFOFGroupID").i[k] == B.at("SubhaloID").i[k];
                t.central.push_back(cen);
                // mass [Msun] and radii [ckpc] as numpy made them: float32 columns stay float32 (h in float32)
                const double m = c_mass.f[k], rh = c_rhalf.f[k], r2 = cen ? c_r200.f[k] : nan;
                t.mass.push_back(t.mass32 ? double(float(float(m) * 1e10f) / h32) : m * 1e10 / hubble);
                t.r_half.push_back(t.r_half32 ? double(float(rh) / h32) : rh / hubble);
                t.r200c.push_back(t.r200c32 ? double(float(r2) / h32) : r2 / hubble);
                t.pos.push_back({c_pos.f[3 * k], c_pos.f[3 * k + 1], c_pos.f[3 * k + 2]});
                t.spin.push_back({c_spin.f[3 * k], c_spin.f[3 * k + 1], c_spin.f[3 * k + 2]});
            }
            const size_t n = rows.size();
            t.lines.push_back("  subhalo " + std::to_string(sf0) + ": branch of " + std::to_string(n) + " snapshots (" +
                              std::to_string(t.snap.back()) + " .. " + std::to_string(t.snap.front()) + ")");
            for (auto* v : {&t.b_over_a, &t.c_over_a, &t.triax, &t.major_cos}) v->assign(n, nan);
            t.axis0.assign(n, {nan, nan, nan});
            t.shape_done.assign(n, 0);
            t.has_shape.assign(n, 0);
            t.shape_missing.assign(n, 0);
            tracks.push_back(std::move(t));
        }
    } catch (const std::exception& e) {
        say(std::string("lamina halos: ") + e.what());
        return 1;
    }

    // the shapes, one snapshot at a time (its catalogue's lengths read once for every halo there)
    try {
        std::map<int64_t, std::vector<std::pair<size_t, size_t>>, std::greater<int64_t>> at_snap;
        for (size_t w = 0; w < tracks.size(); w++)
            for (size_t i = 0; i < tracks[w].snap.size(); i++) at_snap[tracks[w].snap[i]].push_back({w, i});
        for (const auto& [s, list] : at_snap) {
            std::vector<int64_t> sids;
            for (const auto& [w, i] : list) sids.push_back(tracks[w].subfind_id[i]);
            std::vector<std::pair<int64_t, int64_t>> ranges;
            try {
                ranges = subhalo_particle_ranges(root, s, sids);
            } catch (const DataMissing&) {
                for (const auto& [w, i] : list) tracks[w].shape_missing[i] = 1;
                continue;
            }
            std::unique_ptr<SnapshotParticles> parts;
            bool no_parts = false;
            for (size_t q = 0; q < list.size(); q++) {
                Track& t = tracks[list[q].first];
                const size_t i = list[q].second;
                const auto [off, len] = ranges[q];
                if (len == 0) continue;                       // no particles: too few for a tensor
                if (no_parts) {
                    t.shape_missing[i] = 1;
                    continue;
                }
                std::vector<double> xyz;
                try {
                    if (!parts) parts = std::make_unique<SnapshotParticles>(snapdir_path(sim, int(s)), s);
                    xyz = parts->coordinates(off, len, max_particles);
                } catch (const DataMissing&) {
                    if (!parts) no_parts = true;
                    t.shape_missing[i] = 1;
                    continue;
                }
                if (int64_t(xyz.size() / 3) < kMinShapeParticles) continue;
                const HaloShape sh = shape_from_coords(xyz, t.pos[i].data(), box_h);
                t.b_over_a[i] = sh.b_over_a;
                t.c_over_a[i] = sh.c_over_a;
                t.triax[i] = sh.triaxiality;
                t.axis0[i] = sh.axes[0];
                t.shape_done[i] = 1;
                bool finite = true;                           // np.isfinite(axes[i]).all()
                for (const auto& v : sh.axes)
                    for (double x : v) finite = finite && std::isfinite(x);
                t.has_shape[i] = finite;
            }
        }
    } catch (const std::exception& e) {
        say(std::string("lamina halos: ") + e.what());
        return 1;
    }
    // orientation drift against the latest snapshot, and each halo's lines
    for (Track& t : tracks) {
        const size_t n = t.snap.size();
        const bool ref = t.has_shape[0];
        t.spin_cos.resize(n);
        for (size_t i = 0; i < n; i++) {
            t.major_cos[i] = ref && t.has_shape[i] ? unit_cos(t.axis0[i].data(), t.axis0[0].data(), false) : std::nan("");
            t.spin_cos[i] = unit_cos(t.spin[i].data(), t.spin[0].data(), t.spin32);
        }
        std::vector<int64_t> shaped, missing;
        for (size_t i = 0; i < n; i++) {
            if (t.shape_done[i]) shaped.push_back(t.snap[i]);
            if (t.shape_missing[i]) missing.push_back(t.snap[i]);
        }
        if (!shaped.empty())
            t.lines.push_back("    particle shapes at " + std::to_string(shaped.size()) + " snapshots: " +
                              pylist(sorted_unique(shaped)));
        if (!missing.empty()) {
            const std::vector<int64_t> u = sorted_unique(missing);
            t.lines.push_back("    no particle data (groupcat and/or snapshot chunks) at " + std::to_string(u.size()) +
                              " snapshots -> shape skipped there (e.g. " + pylist(u, 6) + "...)");
        }
        if (!t.m_snap.empty()) {
            const std::string ratio = min_ratio > 0 ? " >= 1:" + std::to_string(py_round_int(1.0 / min_ratio)) : "";
            t.lines.push_back("    " + std::to_string(t.m_snap.size()) + " merger(s)" + ratio + " at snaps " +
                              pylist(sorted_unique(t.m_snap)));
        }
    }
    // each halo's lines in the order they were asked for
    {
        size_t q = 0;
        for (size_t w = 0; w <= tracks.size(); w++) {
            for (; q < lost.size() && lost[q].first == int64_t(w); q++) say(lost[q].second);
            if (w < tracks.size())
                for (const std::string& ln : tracks[w].lines) say(ln);
        }
    }

    // the environment, one grid load per snapshot
    std::vector<int64_t> sampled, skipped;
    if (!no_env && !tracks.empty()) {
        EnvOptions eo;
        eo.method = method;
        eo.prefix = prefix;
        eo.averaged = !raw;
        eo.mean_field = gradient != "stored";
        std::map<int64_t, std::vector<std::pair<size_t, size_t>>, std::greater<int64_t>> at_snap;
        for (Track& t : tracks) {
            for (auto* v : {&t.env_density, &t.env_tweb, &t.env_vweb}) v->assign(t.snap.size(), std::nan(""));
        }
        for (size_t w = 0; w < tracks.size(); w++)
            for (size_t i = 0; i < tracks[w].snap.size(); i++) at_snap[tracks[w].snap[i]].push_back({w, i});
        try {
            for (const auto& [s, list] : at_snap) {
                std::vector<std::array<double, 3>> pos;
                for (const auto& [w, i] : list) pos.push_back(tracks[w].pos[i]);
                std::array<std::vector<double>, 3> got;
                const std::string snapdir = snapdir_path(sim, int(s));
                if (!sample_environment(snapdir, root, s, pos, eo, got)) {
                    skipped.push_back(s);
                    continue;
                }
                sampled.push_back(s);
                for (size_t q = 0; q < list.size(); q++) {
                    Track& t = tracks[list[q].first];
                    const size_t i = list[q].second;
                    t.env_density[i] = got[0][q];
                    t.env_tweb[i] = got[1][q];
                    t.env_vweb[i] = got[2][q];
                }
            }
        } catch (const std::exception& e) {
            say(std::string("lamina halos: ") + e.what());
            return 1;
        }
        if (!sampled.empty())
            say("  environment sampled at " + std::to_string(sampled.size()) + " snapshots (" +
                std::to_string(sampled.back()) + ".." + std::to_string(sampled.front()) + ")");
        if (!skipped.empty())
            say("  no field grids at " + std::to_string(skipped.size()) +
                " snapshots -> environment NaN there (e.g. " + pylist(skipped, 6) + "...)");
    }

    // the table
    try {
        TableWriter tw(out);
        tw.attr("format", kFormat);
        tw.attr("sim", sim);
        tw.attr("start_snap", start_snap);
        tw.attr("tree_dir", tree_dir);
        tw.attr("n_chunks", int64_t(ts->paths().size()));
        tw.attr("hubble", hubble);
        tw.attr("box_ckpc_h", box_h);
        tw.attr("min_ratio", min_ratio);
        tw.attr("max_particles", max_particles);
        tw.attr("environment", !no_env);
        tw.attr("method", method);
        tw.attr("prefix", prefix);
        tw.attr("raw", raw);
        tw.attr("ps_gradient", gradient);
        tw.attr("n_halos", int64_t(tracks.size()));
        tw.i64("asked", subhalos);
        tw.i64("not_tracked", not_found);
        tw.i64("env_sampled_snaps", sampled);
        tw.i64("env_skipped_snaps", skipped);
        auto put = [&](const std::string& name, const std::vector<double>& v, bool f32) {
            if (!f32) return tw.f64(name, v);
            std::vector<float> w(v.begin(), v.end());
            tw.f32(name, w);
        };
        for (size_t w = 0; w < tracks.size(); w++) {
            const Track& t = tracks[w];
            const std::string pre = "halo" + std::to_string(w) + "_";
            const hsize_t n = hsize_t(t.snap.size());
            tw.attr(pre + "subfind0", t.subfind0);
            tw.i64(pre + "snap", t.snap);
            tw.f64(pre + "redshift", t.redshift);
            tw.i64(pre + "subfind_id", t.subfind_id);
            tw.u8(pre + "central", t.central);
            put(pre + "mass_msun", t.mass, t.mass32);
            put(pre + "r_half_ckpc", t.r_half, t.r_half32);
            put(pre + "r200c_ckpc", t.r200c, t.r200c32);
            tw.f64(pre + "b_over_a", t.b_over_a);
            tw.f64(pre + "c_over_a", t.c_over_a);
            tw.f64(pre + "triaxiality", t.triax);
            tw.f64(pre + "major_axis_cos", t.major_cos);
            tw.f64(pre + "spin_cos", t.spin_cos);
            std::vector<double> p;
            for (const auto& x : t.pos) p.insert(p.end(), x.begin(), x.end());
            tw.f64(pre + "pos_ckpc_h", p, {n, 3});
            tw.u8(pre + "shape_missing", t.shape_missing);
            tw.i64(pre + "merger_snap", t.m_snap);
            tw.f64(pre + "merger_redshift", t.m_redshift);
            tw.f64(pre + "merger_ratio", t.m_ratio);
            tw.f64(pre + "merger_sec_mass", t.m_sec_mass);
            tw.f64(pre + "merger_main_mass", t.m_main_mass);
            tw.i64(pre + "merger_sec_subfind", t.m_sec_subfind);
            if (!no_env) {
                tw.f64(pre + "env_density", t.env_density);
                tw.f64(pre + "env_tweb", t.env_tweb);
                tw.f64(pre + "env_vweb", t.env_vweb);
            }
        }
        tw.close();
    } catch (const std::exception& e) {
        say(std::string("lamina halos: ") + e.what());
        return 1;
    }
    say("lamina halos: " + std::to_string(tracks.size()) + " subhalo(s) tracked -> " + out);
    return 0;
}

}  // namespace lamina
