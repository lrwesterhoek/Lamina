// lamina halos: the numbers plot_halo_tracking.py drew -- (sub)halos followed back along their SubLink main-progenitor
// branch from --start-snap: their size (mass, half-mass radius, R200c of a FoF central), the shape and orientation of
// their member particles where the group catalogue and the snapshot chunks are on disk (the mass tensor, its axis
// ratios, triaxiality and the major axis against the latest snapshot's), the spin direction against the latest, the
// mergers onto the branch (a secondary progenitor's largest past mass against the branch's mass at that snapshot,
// Rodriguez-Gomez et al. 2015) and the field environment at the halo from each snapshot's DTFE / PS-DTFE grids
// (rho / rho_bar trilinear).
//
// Beside the port, off unless asked (the GUI's figure set asks): the density smoothed on given scales at the halo
// (--env-smooth), the tidal tensor there with its eigen-frame, web class and the spin and shape axes against it
// (--tidal-smooth), the nearest void of each snapshot's catalogue in its radius (--voids), and the shape by the
// iterative reduced inertia tensor within R200c (--shape-iterative), at every snapshot of the branch with grids
// (particles).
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

#include "../posix_compat.h"
#include <omp.h>

#include "cli.h"
#include "fieldset.h"
#include "grid_input.h"
#include "groupcat.h"
#include "h5util.h"
#include "halo_env.h"
#include "numpy_ops.h"
#include "shells.h"
#include "spectral.h"
#include "splashback.h"
#include "stage_sums.h"
#include "sublink.h"
#include "table_io.h"
#include "tools.h"
#include "void_source.h"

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
    std::vector<double> env_density;
    // the additions
    std::vector<double> r200_raw;                                 // ckpc/h of a central, else NaN
    std::vector<std::array<std::array<double, 3>, 3>> axes_all;   // the mass tensor's axes (major .. minor)
    std::vector<double> it_q, it_s, it_triax, it_major, it_r0;    // --shape-iterative (radii in ckpc/h)
    std::vector<std::array<std::array<double, 3>, 3>> it_axes;
    std::vector<int64_t> it_n, it_iter;
    std::vector<uint8_t> it_conv;
    std::vector<double> env_smooth;                               // (n, scales)
    std::vector<double> tidal_ev, tidal_vec;                      // (n, 3), (n, 3, 3)
    std::vector<int8_t> web;
    std::vector<double> spin_tidal, major_tidal, minor_tidal;     // (n, 3): |cos| with e_1, e_2, e_3
    std::vector<double> void_x, void_r, void_xi;  // void_xi: in units of the voids' underdense (delta08) radius
    std::vector<int64_t> void_row;
    // the evolution: a fixed frame (rows: its axes in box components), the images in it, the shape by radius, the
    // directions in it; r_ref (ckpc/h): the images' half-width unit
    std::array<std::array<double, 3>, 3> frame{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    int64_t frame_snap = -1;
    std::string frame_source = "none";
    double r_ref = std::nan("");
    std::vector<float> img;                       // (n, 3 planes, P, P): particles per pixel
    std::vector<int64_t> img_n;
    std::vector<double> img_half, it_ell;         // (n) ckpc/h, (n, 3 planes, 3): the R200c ellipsoid's shadow
    std::vector<double> sr_q, sr_s, sr_major, sr_axes, sr_ell;   // (n, nr), .., (n, nr, 3, 3), (n, nr, 3 planes, 3)
    std::vector<int64_t> sr_n;
    std::vector<uint8_t> sr_conv;
    std::vector<double> r_conv;                   // (n) ckpc/h: Power et al.'s convergence radius
    std::vector<double> dirs;                     // (n, 5, 3): major, minor, spin, e_1, e_3 in the frame
    // the merger tree: every progenitor above the mass cut, depth first from the root
    std::vector<int64_t> tr_snap, tr_desc, tr_subfind, tr_lane;
    std::vector<double> tr_mass, tr_y, tr_redshift;
    std::vector<uint8_t> tr_main;
    std::vector<std::array<double, 3>> tr_pos;
    std::vector<double> tr_env, tr_void_x;        // (nodes, scales), (nodes)
    std::vector<int8_t> tr_web;
};

// The image planes of the frame (axis pairs: major-intermediate, major-minor, intermediate-minor).
constexpr int kPlanes[3][2] = {{0, 1}, {0, 2}, {1, 2}};

// The shadow of an ellipsoid (semi-axes L along the unit rows V, box components) on each frame plane: semi-major,
// semi-minor and the angle of the semi-major axis from the plane's first axis.
void shadows(const double L[3], const double V[3][3], const std::array<std::array<double, 3>, 3>& F, double* out9) {
    double C[3][3] = {};
    for (int k = 0; k < 3; k++)
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) C[a][b] += L[k] * L[k] * V[k][a] * V[k][b];
    double Cf[3][3] = {};
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            for (int c = 0; c < 3; c++)
                for (int d = 0; d < 3; d++) Cf[a][b] += F[size_t(a)][size_t(c)] * C[c][d] * F[size_t(b)][size_t(d)];
    for (int p = 0; p < 3; p++) {
        const int a = kPlanes[p][0], b = kPlanes[p][1];
        const double xx = Cf[a][a], yy = Cf[b][b], xy = Cf[a][b];
        const double tr = 0.5 * (xx + yy), det = std::sqrt(std::max(0.0, 0.25 * (xx - yy) * (xx - yy) + xy * xy));
        out9[3 * p] = std::sqrt(std::max(0.0, tr + det));
        out9[3 * p + 1] = std::sqrt(std::max(0.0, tr - det));
        out9[3 * p + 2] = 0.5 * std::atan2(2 * xy, xx - yy);
    }
}

// A merger-tree diagram's rows: every branch (the nodes of one lane, depth first) on one row, the main branch on row 0;
// a branch goes on the first free row away from its parent's (on the main branch's: alternately above and below), free
// meaning that no branch there spans its snapshots up to the one it merges at.
std::vector<double> tree_layout(const std::vector<int64_t>& snap, const std::vector<int64_t>& desc,
                                const std::vector<int64_t>& lane) {
    const size_t n = snap.size();
    std::map<int64_t, size_t> first;                       // lane -> its first node (depth first: its latest)
    std::vector<int64_t> order;
    std::map<int64_t, int64_t> lo;                         // lane -> its earliest snapshot
    for (size_t i = 0; i < n; i++) {
        if (first.emplace(lane[i], i).second) order.push_back(lane[i]);
        auto [it, fresh] = lo.emplace(lane[i], snap[i]);
        if (!fresh) it->second = std::min(it->second, snap[i]);
    }
    std::map<int64_t, int64_t> row;
    std::map<int64_t, std::vector<std::pair<int64_t, int64_t>>> used;   // row -> the [lo, hi) spans on it
    int64_t below = 0;
    for (int64_t L : order) {
        const size_t f = first[L];
        const int64_t d = desc[f];
        const int64_t a = lo[L], b = d >= 0 ? snap[size_t(d)] : snap[f] + 1;
        int64_t r = 0;
        if (d >= 0) {
            const int64_t pr = row[lane[size_t(d)]];
            const int64_t side = pr > 0 ? 1 : pr < 0 ? -1 : (below++ % 2 ? -1 : 1);
            for (r = pr + side;; r += side) {
                bool free = true;
                for (const auto& [x, y] : used[r]) free = free && !(a < y && x < b);
                if (free) break;
            }
        }
        row[L] = r;
        used[r].push_back({a, b});
    }
    std::vector<double> y(n);
    for (size_t i = 0; i < n; i++) y[i] = double(row[lane[i]]);
    return y;
}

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

// ------------------------------------------------------------------ the particles
constexpr int64_t kBatchBytes = int64_t(3) << 29;   // the particles held at a time: 1.5 GB (and one halo's more)

// One halo at one snapshot, its particles read.
struct HaloParticles {
    size_t track = 0, at = 0;                          // the halo and its place on the branch
    std::shared_ptr<const SnapshotParticles::Stored> x;
    int64_t first = 0;                                 // the snapshot's particle x begins at
    double factor = 1.0;
    int64_t off = 0, len = 0, step = 1;                // the subhalo's particles, every step-th measured
    int64_t goff = 0, glen = 0, gstep = 1;             // its group's (glen 0: not read)
    HaloOffsets p;
    double r0 = 0;                                     // R200c, a satellite: its farthest particle
    bool draw = false;
    double at_axis(int64_t particle, int a) const { return x->at(size_t(3 * (particle - first) + a)) * factor; }
    HaloOffsets offsets(int64_t from, int64_t count, int64_t every, const double centre[3], double box) const {
        HaloOffsets o;
        const int64_t m = (count - 1) / every + 1;
        o.d.resize(size_t(3 * m));
        o.r2.resize(size_t(m));
        for (int64_t i = 0; i < m; i++) {
            double r2 = 0;
            for (int a = 0; a < 3; a++) {
                const double dd = min_image(at_axis(from + i * every, a) - centre[a], box);
                o.d[size_t(3 * i + a)] = dd;
                r2 += dd * dd;
            }
            o.r2[size_t(i)] = r2;
        }
        return o;
    }
};

// ------------------------------------------------------------------ the environment
// A grid file of n^3 values of 4 or 8 bytes (np.fromfile's check: a size that is not is no grid).
class GridFile {
public:
    GridFile(const std::string& path, int64_t n, int bytes) : path_(path), cells_(n * n * n), bytes_(bytes) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw DataMissing("cannot read " + path);
        struct stat st;
        if (::fstat(fd_, &st) != 0 || uint64_t(st.st_size) != uint64_t(cells_) * uint64_t(bytes)) {
            ::close(fd_);
            throw DataMissing(path + ": not a " + std::to_string(n) + "^3 grid");
        }
    }
    ~GridFile() { ::close(fd_); }
    GridFile(const GridFile&) = delete;
    GridFile& operator=(const GridFile&) = delete;
    int bytes() const { return bytes_; }
    template <class T>
    void read(int64_t at, int64_t count, T* out) const {
        char* dst = reinterpret_cast<char*>(out);
        const int64_t size = count * int64_t(sizeof(T));
        for (int64_t got = 0; got < size;) {
            const ssize_t r = ::pread(fd_, dst + got, size_t(size - got), off_t(at * int64_t(sizeof(T)) + got));
            if (r <= 0) throw DataMissing("cannot read " + path_);
            got += r;
        }
    }
    // numpy's mean of the values, in their own type: pairwise_sum's halves down to 2^20 values each read and summed by a
    // thread, then added as it adds them
    template <class T>
    double mean() const {
        std::vector<std::pair<int64_t, int64_t>> parts;
        const std::function<void(int64_t, int64_t)> split = [&](int64_t at, int64_t n) {
            if (n <= kPart) return void(parts.emplace_back(at, n));
            const int64_t half = n / 2 - n / 2 % 8;
            split(at, half);
            split(at + half, n - half);
        };
        split(0, cells_);
        std::vector<T> sums(parts.size());
        bool bad = false;
#pragma omp parallel
        {
            std::vector<T> buf(static_cast<size_t>(kPart));
#pragma omp for schedule(dynamic, 1)
            for (size_t p = 0; p < parts.size(); p++) try {
                read(parts[p].first, parts[p].second, buf.data());
                sums[p] = pairwise_sum<T, T>(buf.data(), parts[p].second);
            } catch (const std::exception&) {
#pragma omp atomic write
                bad = true;
            }
        }
        if (bad) throw DataMissing("cannot read " + path_);
        size_t next = 0;
        const std::function<T(int64_t)> add = [&](int64_t n) {
            if (n <= kPart) return sums[next++];
            const int64_t half = n / 2 - n / 2 % 8;
            const T a = add(half), b = add(n - half);
            return T(a + b);
        };
        return double(add(cells_)) / double(cells_);
    }

private:
    static constexpr int64_t kPart = int64_t(1) << 20;
    std::string path_;
    int64_t cells_ = 0;
    int bytes_ = 4, fd_ = -1;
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

struct EnvOptions {
    std::string method = "auto", prefix;
    bool averaged = true;
};

// environment.sample_fields_at(sim, snap, pos, ('density',)) for the positions 'frac' (box fractions): false
// when the snapshot has no grid set, box or grid size (the Python's FileNotFoundError / ValueError: the snapshot is
// skipped); a field it lacks stays NaN.
bool sample_environment(const std::string& snapdir, const fs::path& sim_root, int64_t snap,
                        const std::vector<std::array<double, 3>>& pos, const EnvOptions& eo,
                        std::vector<double>& out) {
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
    std::vector<double> got(m, std::nan(""));
    try {
        if (fs.has("density")) {               // rho / rho_bar through the grid's own mean (mass conservation)
            const GridFile g(fs.field_path("density"), n, fs.dtype_bytes("density"));
            if (g.bytes() == 4) {
                const float m32 = float(g.mean<float>());
                const bool div = double(m32) > 0;
                const auto gv = view(n, [&](int64_t i) {
                    float v;
                    g.read(i, 1, &v);
                    return div ? double(v / m32) : double(v);
                });
                for (size_t k = 0; k < m; k++) got[k] = sample_periodic(gv, frac[k].data());
            } else {
                const double mean = g.mean<double>();
                const bool div = mean > 0;
                const auto gv = view(n, [&](int64_t i) {
                    double v;
                    g.read(i, 1, &v);
                    return div ? v / mean : v;
                });
                for (size_t k = 0; k < m; k++) got[k] = sample_periodic(gv, frac[k].data());
            }
        }
    } catch (const std::exception&) {   // a grid that is no n^3 grid (the Python's ValueError)
        return false;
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
        const std::string dn = d.path().filename().generic_string();
        if (dn.rfind("snapdir_", 0) != 0 || !d.is_directory(ec)) continue;
        for (const auto& e : fs::directory_iterator(d.path(), ec)) {
            const std::string n = e.path().filename().generic_string();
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
    const h5::Id f = h5::open_file(p.generic_string());
    const h5::Id h = h5::open_group(f, "Header");
    const double hubble = h5::attr_doubles(h, "HubbleParam").at(0);
    double box = h5::attr_doubles(h, "BoxSize").at(0);
    if (pick[0].second.find("combined") != std::string::npos) box *= hubble;   // h-free ckpc -> ckpc/h
    return {hubble, box};
}

}  // namespace

int run_halos(int argc, char** argv) {
    std::string sim, data_root, out, method = "auto", prefix;
    int64_t start_snap = 99, n_halos = 5, max_particles = 2'000'000;
    std::vector<int64_t> subhalos;
    double min_ratio = 0.1;
    bool no_env = false, raw = false;
    int threads = 0;
    // the additions
    std::vector<double> env_smooth;
    double tidal_smooth = 0, lambda_th = 0, void_smooth = 0, shape_tol = 1e-3;
    bool voids = false, shape_iter = false;
    int shape_max_iter = 100, void_footprint = 0, images = 0;
    double image_extent = 1.5, tree_min_ratio = 1e-3;
    std::string image_scale = "r200c";
    int64_t tree_max_nodes = 20000;
    bool tree = false;
    std::vector<double> shape_radii;
    std::string void_gate = "none";
    std::string void_sample = "resolved", void_radius = "r_v", void_definition = "crossing", void_cache, shape_keep = "major";
    std::string shape_weight = "unweighted", shape_region = "shell";
    double shape_shell_dex = 0.1;
    int64_t shape_min_particles = 300;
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
        ("out,o", po::value(&out), "the table to write (HDF5)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description more("Beside the tracker's numbers (each off unless given)");
    more.add_options()
        ("env-smooth", po::value(&env_smooth)->multitoken(), "the density (rho / rho_bar) smoothed by a Gaussian of each of these radii in Mpc, at the halo at every snapshot with grids")
        ("tidal-smooth", po::value(&tidal_smooth), "the tidal tensor of the density smoothed on this radius in Mpc at the halo: its eigenvalues and axes, the web class, and the spin and shape axes against the axes (0: none, the default)")
        ("lambda-th", po::value(&lambda_th), "the web class's eigenvalue threshold (default 0)")
        ("voids", po::bool_switch(&voids), "the nearest void of each snapshot's catalogue (built where none is cached) in units of its radius, and whether the halo is inside it")
        ("void-smooth-mpc", po::value(&void_smooth), "the catalogue's smoothing in Mpc (default: the production smoothing, as lamina voids)")
        ("void-footprint", po::value(&void_footprint), "the catalogue's minima window in cells (odd; default: as lamina voids)")
        ("void-gate", po::value(&void_gate), "the catalogue's resolution gate: none (default), voids of any size, or ellipsoid, without the largest")
        ("void-sample", po::value(&void_sample), "resolved (default) or deep voids")
        ("void-radius", po::value(&void_radius), "r_v (default) or r_eff")
        ("void-definition", po::value(&void_definition), "which R_v: crossing (default), delta08 or ridge")
        ("void-cache-dir", po::value(&void_cache), "where catalogues are written (default: beside the grids when writable); one beside the grids is still read")
        ("shape-iterative", po::bool_switch(&shape_iter), "also the shape by the iterative shape tensor (Allgood et al. 2006; Zemp et al. 2011) within the ellipsoid from the sphere of R200c (a satellite: of its farthest particle)")
        ("shape-weight", po::value(&shape_weight), "the iterative shapes' tensor: unweighted (default; Zemp et al. 2011: the reduced tensor's 1 / r^2 weight makes shapes rounder) or reduced (Allgood et al. 2006)")
        ("shape-keep", po::value(&shape_keep), "an enclosed iterative ellipsoid keeps the radius as its major semi-axis (major, default: the shape at that radius, as Zemp et al.) or the sphere's volume (volume)")
        ("shape-min-particles", po::value(&shape_min_particles), "an iterative shape needs at least this many particles in its region (default 300: Bett et al. 2007; Zemp et al. ask a few thousand for percent accuracy)")
        ("shape-region", po::value(&shape_region), "the --shape-radii shapes: shell (default: the ellipsoidal shell of --shape-shell-dex about each radius, the local shape, as Zemp et al. recommend) or enclosed (the whole ellipsoid)")
        ("shape-shell-dex", po::value(&shape_shell_dex), "the shells' width in log10 of the ellipsoidal radius (default 0.1)")
        ("shape-tol", po::value(&shape_tol), "converged when q and s change by less than this fraction (default 0.001)")
        ("shape-max-iter", po::value(&shape_max_iter), "at most this many iterations (default 100)")
        ("shape-radii", po::value(&shape_radii)->multitoken(), "also the iterative shape within each of these fractions of R200c (a satellite: of its farthest particle) at every snapshot: the shape against radius")
        ("images", po::value(&images), "images of the halo's particles (its FoF group's for a central) in a frame fixed at the latest snapshot with a shape, three projections of this many pixels a side, with the shadows of the --shape-radii ellipsoids (0: none, the default)")
        ("image-extent", po::value(&image_extent), "the images' half-width in units of R200c (a satellite: of its farthest particle) (default 1.5)")
        ("image-scale", po::value(&image_scale), "r200c (default): each snapshot's image in units of that snapshot's R200c, so the shape fills every panel; fixed: every image at the latest R200c (comoving), so the growth shows")
        ("tree", po::bool_switch(&tree), "the halo's whole merger tree (every branch whose peak mass reaches --tree-min-ratio of the halo's), laid out for a diagram, with the environment additions at its nodes")
        ("tree-min-ratio", po::value(&tree_min_ratio), "a progenitor branch whose largest mass along its own main branch stays below this fraction of the halo's mass is left out whole, with its progenitors (the main branch never is; default 0.001)")
        ("tree-max-nodes", po::value(&tree_max_nodes), "at most this many nodes per tree: those of the branches of largest peak mass kept, with their descendants (default 20000)");
    opts.add(more);
    po::variables_map vm;
    if (!cli_parse("halos", argc, argv, opts, po::positional_options_description(), vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (out.empty()) return say("lamina halos: give -o <table.h5> ('lamina halos --help')"), 2;
    if (method != "auto" && method != "ps" && method != "dtfe") return say("lamina halos: --estimator is auto, ps or dtfe"), 2;
    if (n_halos < 0 || max_particles < 1) return say("lamina halos: --n-halos and --max-particles must be positive"), 2;
    for (double r : env_smooth)
        if (!(r >= 0) || !std::isfinite(r)) return say("lamina halos: --env-smooth takes radii >= 0 in Mpc"), 2;
    if (!(tidal_smooth >= 0) || !std::isfinite(lambda_th)) return say("lamina halos: --tidal-smooth must be >= 0 and --lambda-th finite"), 2;
    if (void_sample != "resolved" && void_sample != "deep") return say("lamina halos: --void-sample is resolved or deep"), 2;
    if (void_radius != "r_v" && void_radius != "r_eff") return say("lamina halos: --void-radius is r_v or r_eff"), 2;
    if (void_definition != "crossing" && void_definition != "delta08" && void_definition != "ridge")
        return say("lamina halos: --void-definition is crossing, delta08 or ridge"), 2;
    if (!(void_smooth >= 0)) return say("lamina halos: --void-smooth-mpc must be >= 0"), 2;
    if (void_gate != "ellipsoid" && void_gate != "none") return say("lamina halos: --void-gate is none or ellipsoid"), 2;
    if (void_footprint < 0 || (void_footprint > 0 && void_footprint % 2 == 0))
        return say("lamina halos: --void-footprint takes an odd number of cells"), 2;
    if (shape_keep != "volume" && shape_keep != "major") return say("lamina halos: --shape-keep is volume or major"), 2;
    if (shape_weight != "unweighted" && shape_weight != "reduced") return say("lamina halos: --shape-weight is unweighted or reduced"), 2;
    if (shape_region != "shell" && shape_region != "enclosed") return say("lamina halos: --shape-region is shell or enclosed"), 2;
    if (!(shape_shell_dex > 0) || !(shape_shell_dex <= 1)) return say("lamina halos: --shape-shell-dex must be in (0, 1]"), 2;
    if (shape_min_particles < 10) return say("lamina halos: --shape-min-particles must be at least 10"), 2;
    if (!(shape_tol > 0) || shape_max_iter < 1) return say("lamina halos: --shape-tol must be positive, --shape-max-iter at least 1"), 2;
    for (double f : shape_radii)
        if (!(f > 0) || !std::isfinite(f)) return say("lamina halos: --shape-radii takes positive fractions of R200c"), 2;
    if (images < 0 || images > 1024 || !(image_extent > 0)) return say("lamina halos: --images takes 0 to 1024 pixels, --image-extent a positive size"), 2;
    if (image_scale != "r200c" && image_scale != "fixed") return say("lamina halos: --image-scale is r200c or fixed"), 2;
    if (!(tree_min_ratio >= 0) || tree_max_nodes < 1) return say("lamina halos: --tree-min-ratio must be >= 0, --tree-max-nodes at least 1"), 2;
    const size_t n_env = env_smooth.size(), nr = shape_radii.size();
    const bool tidal = tidal_smooth > 0;
    const size_t P = size_t(images);
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());          // the catalogues it builds: their transforms threaded, as lamina voids
    if (!data_root.empty()) ::setenv("LAMINA_DATA_ROOT", data_root.c_str(), 1);
    h5::quiet();
    StageSums stages;                                 // (LAMINA_TIMING=1)
    using Span = StageSums::Span;

    fs::path root;
    std::unique_ptr<SubLinkTrees> ts;
    std::string tree_dir;
    double hubble = 0, box_h = 0;
    std::map<int64_t, double> ztab;
    try {
        const Span span(stages, "open");
        sim = require_sim(sim);
        root = sim_dir(sim);
        tree_dir = SubLinkTrees::find_dir(root.generic_string());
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
        const Span span(stages, "branches and trees");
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
                t.r200_raw.push_back(cen && c_r200.f[k] > 0 ? c_r200.f[k] : nan);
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
            const std::array<double, 3> nan3{nan, nan, nan};
            t.axes_all.assign(n, {nan3, nan3, nan3});
            if (shape_iter) {
                for (auto* v : {&t.it_q, &t.it_s, &t.it_triax, &t.it_major, &t.it_r0}) v->assign(n, nan);
                t.it_axes.assign(n, {nan3, nan3, nan3});
                t.it_n.assign(n, 0);
                t.it_iter.assign(n, 0);
                t.it_conv.assign(n, 0);
            }
            t.env_smooth.assign(n * n_env, nan);
            if (tidal) {
                t.tidal_ev.assign(n * 3, nan);
                t.tidal_vec.assign(n * 9, nan);
                t.web.assign(n, -1);
                for (auto* v : {&t.spin_tidal, &t.major_tidal, &t.minor_tidal}) v->assign(n * 3, nan);
            }
            if (voids) {
                t.void_x.assign(n, nan);
                t.void_xi.assign(n, nan);
                t.void_r.assign(n, nan);
                t.void_row.assign(n, -1);
            }
            if (nr) {
                for (auto* v : {&t.sr_q, &t.sr_s, &t.sr_major}) v->assign(n * nr, nan);
                t.sr_axes.assign(n * nr * 9, nan);
                t.sr_ell.assign(n * nr * 9, nan);
                t.sr_n.assign(n * nr, 0);
                t.sr_conv.assign(n * nr, 0);
                t.r_conv.assign(n, nan);
            }
            if (P) {
                t.img.assign(n * 3 * P * P, 0.0f);
                t.img_n.assign(n, 0);
                t.img_half.assign(n, nan);
                if (shape_iter) t.it_ell.assign(n * 9, nan);
            }
            t.dirs.assign(n * 15, nan);
            for (size_t i = 0; i < n && !(t.r_ref > 0); i++) t.r_ref = t.r200_raw[i];   // the latest R200c
            if (tree) {                               // the whole tree below the node, depth first, first progenitor first
                const std::vector<std::string> tcols{"SubhaloID", "FirstProgenitorID", "NextProgenitorID", "SnapNum",
                                                     "SubhaloMass", "SubhaloPos", "SubfindID"};
                const auto [tlo, tn] = ts->subtree_rows(node);
                const SubLinkTrees::Rows T = ts->read_rows(node.chunk, tlo, tn, tcols);
                const auto& sid = T.at("SubhaloID").i;
                const auto& fp = T.at("FirstProgenitorID").i;
                const auto& np = T.at("NextProgenitorID").i;
                const auto& sn = T.at("SnapNum").i;
                const auto& sfi = T.at("SubfindID").i;
                const auto& tm = T.at("SubhaloMass").f;
                const auto& tp = T.at("SubhaloPos").f;
                auto at = [&](int64_t r) { return size_t(r - T.lo); };
                const double m_root = tm[at(node.row)], cut = tree_min_ratio * m_root;
                // each row's peak mass along its own main branch (progenitors are stored after their descendant): a
                // branch is kept or dropped whole by it, so a halo stripped while it falls in still shows
                std::vector<double> peak(size_t(T.n));
                for (int64_t r = T.lo + T.n - 1; r >= T.lo; r--) {
                    const size_t k = at(r);
                    peak[k] = tm[k];
                    if (fp[k] == -1) continue;
                    const int64_t pr = r + (fp[k] - sid[k]);
                    if (pr > r && T.holds(pr) && peak[at(pr)] > peak[k]) peak[k] = peak[at(pr)];
                }
                struct Item { int64_t row, desc, lane; bool main, first; };
                std::vector<Item> stack{{node.row, -1, 0, true, true}};
                std::vector<double> tr_peak;
                int64_t lanes = 0;
                while (!stack.empty()) {
                    const Item it = stack.back();
                    stack.pop_back();
                    if (!T.holds(it.row)) continue;
                    const size_t k = at(it.row);
                    if (!it.first && !(peak[k] >= cut)) continue;    // a branch below the cut: with its progenitors
                    tr_peak.push_back(peak[k]);
                    const int64_t me = int64_t(t.tr_snap.size());
                    t.tr_snap.push_back(sn[k]);
                    const auto z = ztab.find(sn[k]);
                    t.tr_redshift.push_back(z != ztab.end() ? z->second : nan);
                    t.tr_desc.push_back(it.desc);
                    t.tr_subfind.push_back(sfi[k]);
                    t.tr_lane.push_back(it.lane);
                    t.tr_mass.push_back(t.mass32 ? double(float(float(tm[k]) * 1e10f) / h32) : tm[k] * 1e10 / hubble);
                    t.tr_main.push_back(it.main);
                    t.tr_pos.push_back({tp[3 * k], tp[3 * k + 1], tp[3 * k + 2]});
                    // the progenitors: the next ones (new lanes) under the first, so the first is walked first
                    const int64_t f = fp[k];
                    if (f == -1) continue;
                    const int64_t frow = it.row + (f - sid[k]);
                    std::vector<int64_t> others;
                    if (T.holds(frow))
                        for (int64_t q = np[at(frow)], hop = 0; q != -1 && hop <= T.n; hop++) {
                            const int64_t qrow = it.row + (q - sid[k]);
                            if (!T.holds(qrow)) break;
                            others.push_back(qrow);
                            q = np[at(qrow)];
                        }
                    for (auto r = others.rbegin(); r != others.rend(); ++r) stack.push_back({*r, me, ++lanes, false, false});
                    stack.push_back({frow, me, it.lane, it.main, true});
                }
                if (int64_t(t.tr_snap.size()) > tree_max_nodes) {        // the heaviest branches, with their descendants
                    std::vector<size_t> order(t.tr_snap.size());
                    for (size_t q = 0; q < order.size(); q++) order[q] = q;
                    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        return tr_peak[a] > tr_peak[b] || (tr_peak[a] == tr_peak[b] && t.tr_mass[a] > t.tr_mass[b]);
                    });
                    std::vector<uint8_t> keep(order.size(), 0);
                    int64_t kept = 0;
                    for (size_t q : order) {
                        if (kept >= tree_max_nodes) break;
                        for (int64_t c = int64_t(q); c >= 0 && !keep[size_t(c)]; c = t.tr_desc[size_t(c)]) {
                            keep[size_t(c)] = 1;
                            kept++;
                        }
                    }
                    std::vector<int64_t> newi(keep.size(), -1);
                    int64_t m = 0;
                    for (size_t q = 0; q < keep.size(); q++)
                        if (keep[q]) newi[q] = m++;
                    auto squeeze = [&](auto& v) {
                        size_t o = 0;
                        for (size_t q = 0; q < keep.size(); q++)
                            if (keep[q]) v[o++] = v[q];
                        v.resize(o);
                    };
                    for (size_t q = 0; q < keep.size(); q++)
                        if (keep[q] && t.tr_desc[q] >= 0) t.tr_desc[q] = newi[size_t(t.tr_desc[q])];
                    squeeze(t.tr_snap);
                    squeeze(t.tr_redshift);
                    squeeze(t.tr_desc);
                    squeeze(t.tr_subfind);
                    squeeze(t.tr_lane);
                    squeeze(t.tr_mass);
                    squeeze(t.tr_main);
                    squeeze(t.tr_pos);
                }
                t.tr_y = tree_layout(t.tr_snap, t.tr_desc, t.tr_lane);
                t.tr_env.assign(t.tr_snap.size() * n_env, nan);
                t.tr_void_x.assign(t.tr_snap.size(), nan);
                t.tr_web.assign(t.tr_snap.size(), -1);
                t.lines.push_back("    merger tree: " + std::to_string(t.tr_snap.size()) + " nodes above " +
                                  fmt_g(tree_min_ratio) + " of its mass");
            }
            tracks.push_back(std::move(t));
        }
    } catch (const std::exception& e) {
        say(std::string("lamina halos: ") + e.what());
        return 1;
    }

    // the shapes: the snapshots read one after another (HDF5 on this thread, a catalogue's lengths once for every halo
    // there), as many at a time as fit in kBatchBytes, their halos then shared out over the threads
    ShapeSpec it_spec, sr_spec;                           // the R200c ellipsoid; the shape against radius
    it_spec.reduced = shape_weight == "reduced";
    it_spec.keep_volume = shape_keep == "volume";
    it_spec.tol = shape_tol;
    it_spec.max_iter = shape_max_iter;
    it_spec.min_particles = shape_min_particles;
    sr_spec = it_spec;
    sr_spec.shell = shape_region == "shell";
    sr_spec.shell_dex = shape_shell_dex;
    std::vector<HaloParticles> batch;
    auto measure_batch = [&]() {
        std::string error;                                // (an exception must not leave a parallel region)
        auto guarded = [&](auto&& work) {
            try {
                work();
            } catch (const std::exception& e) {
#pragma omp critical(lamina_halos)
                if (error.empty()) error = e.what();
            }
        };
        const size_t nb = batch.size();
        Span span(stages, "mass tensors and convergence radii");
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t b = 0; b < nb; b++)
            guarded([&] {
                HaloParticles& h = batch[b];
                Track& t = tracks[h.track];
                const size_t i = h.at;
                h.p = h.offsets(h.off, h.len, h.step, t.pos[i].data(), box_h);
                const HaloShape sh = shape_from_offsets(h.p.d);
                t.b_over_a[i] = sh.b_over_a;
                t.c_over_a[i] = sh.c_over_a;
                t.triax[i] = sh.triaxiality;
                t.axis0[i] = sh.axes[0];
                bool finite = true;                       // np.isfinite(axes[i]).all()
                for (size_t k = 0; k < 3; k++) {
                    t.axes_all[i][k] = sh.axes[k];
                    for (double x : sh.axes[k]) finite = finite && std::isfinite(x);
                }
                t.shape_done[i] = 1;
                t.has_shape[i] = finite;
                // R200c, a satellite: its farthest particle (ckpc/h)
                h.r0 = t.r200_raw[i];
                if (!(h.r0 > 0)) h.r0 = std::sqrt(*std::max_element(h.p.r2.begin(), h.p.r2.end()));
                // below the convergence radius two-body relaxation has rounded the shapes (Power et al. 2003)
                if (nr) t.r_conv[i] = power_convergence_radius(h.p, t.r200_raw[i], double(h.len) / double(h.p.size()));
            });
        span.end();
        // the iterative shapes: within R200c, and against radius; the longest first
        struct Shape { size_t halo; int radius; };        // radius -1: within R200c
        std::vector<Shape> shapes;
        for (size_t b = 0; b < nb; b++)
            for (int r = shape_iter ? -1 : 0; r < int(nr); r++) shapes.push_back({b, r});
        std::stable_sort(shapes.begin(), shapes.end(), [&](const Shape& a, const Shape& b) {
            return batch[a.halo].p.size() > batch[b.halo].p.size();
        });
        Span iterating(stages, "iterative shapes");
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t q = 0; q < shapes.size(); q++)
            guarded([&] {
                const HaloParticles& h = batch[shapes[q].halo];
                Track& t = tracks[h.track];
                const size_t i = h.at;
                if (shapes[q].radius < 0) {               // from R200c (a satellite: its farthest particle)
                    const IterShape it = iterative_shape(h.p, h.r0, it_spec);
                    t.it_r0[i] = h.r0;
                    t.it_q[i] = it.q;
                    t.it_s[i] = it.s;
                    t.it_triax[i] = it.triaxiality;
                    t.it_major[i] = it.major;
                    for (int k = 0; k < 3; k++)
                        for (int a = 0; a < 3; a++) t.it_axes[i][size_t(k)][size_t(a)] = it.axes[k][a];
                    t.it_n[i] = it.n_used;
                    t.it_iter[i] = it.iterations;
                    t.it_conv[i] = it.converged;
                    return;
                }
                const size_t r = size_t(shapes[q].radius), k = i * nr + r;
                const IterShape it = iterative_shape(h.p, shape_radii[r] * h.r0, sr_spec);
                t.sr_q[k] = it.q;
                t.sr_s[k] = it.s;
                t.sr_major[k] = it.major;
                for (int b = 0; b < 3; b++)
                    for (int a = 0; a < 3; a++) t.sr_axes[k * 9 + size_t(3 * b + a)] = it.axes[b][a];
                t.sr_n[k] = it.n_used;
                t.sr_conv[k] = it.converged;
            });
        iterating.end();
        if (!error.empty()) throw std::runtime_error(error);
        const Span drawing(stages, "images");
        for (HaloParticles& h : batch) {                  // (the later snapshots first)
            Track& t = tracks[h.track];
            const size_t i = h.at;
            // the frame: the latest snapshot's shape axes (the iterative ones when measured), right-handed
            if (t.frame_snap < 0) {
                const bool use_it = shape_iter && std::isfinite(t.it_q[i]);
                if (use_it || t.has_shape[i]) {
                    for (size_t b = 0; b < 2; b++)
                        for (size_t a = 0; a < 3; a++) t.frame[b][a] = use_it ? t.it_axes[i][b][a] : t.axes_all[i][b][a];
                    const auto& e0 = t.frame[0];
                    const auto& e1 = t.frame[1];
                    t.frame[2] = {e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0]};
                    t.frame_snap = t.snap[i];
                    t.frame_source = use_it ? "iterative" : "mass tensor";
                }
            }
            h.p = HaloOffsets();
            h.draw = P && t.frame_snap >= 0;
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t b = 0; b < nb; b++) {
            if (!batch[b].draw) continue;
            guarded([&] {
                const HaloParticles& h = batch[b];
                Track& t = tracks[h.track];
                const size_t i = h.at;
                // the ellipsoids' shadows on the frame's planes
                for (size_t r = 0; r < nr; r++) {
                    const size_t k = i * nr + r;
                    if (!std::isfinite(t.sr_q[k])) continue;
                    const double L[3] = {t.sr_major[k], t.sr_major[k] * t.sr_q[k], t.sr_major[k] * t.sr_s[k]};
                    double V[3][3];
                    for (int c = 0; c < 3; c++)
                        for (int a = 0; a < 3; a++) V[c][a] = t.sr_axes[k * 9 + size_t(3 * c + a)];
                    shadows(L, V, t.frame, &t.sr_ell[k * 9]);
                }
                if (shape_iter && std::isfinite(t.it_q[i])) {
                    const double L[3] = {t.it_major[i], t.it_major[i] * t.it_q[i], t.it_major[i] * t.it_s[i]};
                    double V[3][3];
                    for (int c = 0; c < 3; c++)
                        for (int a = 0; a < 3; a++) V[c][a] = t.it_axes[i][size_t(c)][size_t(a)];
                    shadows(L, V, t.frame, &t.it_ell[i * 9]);
                }
                // the image: the FoF group's particles (a satellite: its host's) around the subhalo, in the frame
                const double half = image_extent * (image_scale == "fixed" && t.r_ref > 0 ? t.r_ref : h.r0);
                if (!(half > 0) || h.glen <= 0) return;
                const int64_t got = (h.glen - 1) / h.gstep + 1;
                const float wgt = float(double(h.glen) / double(got));
                float* im = &t.img[i * 3 * P * P];
                const double scale = double(P) / (2 * half);
                const std::array<std::array<double, 3>, 3> F = t.frame;
                const std::array<double, 3> c = t.pos[i];
                for (int64_t p = 0; p < got; p++) {
                    double d[3], f[3];
                    for (int a = 0; a < 3; a++) d[a] = min_image(h.at_axis(h.goff + p * h.gstep, a) - c[size_t(a)], box_h);
                    bool in = true;
                    for (size_t e = 0; e < 3; e++) {
                        f[e] = F[e][0] * d[0] + F[e][1] * d[1] + F[e][2] * d[2];
                        in = in && std::abs(f[e]) < half;
                    }
                    if (!in) continue;
                    for (int pl = 0; pl < 3; pl++) {
                        const size_t ix = std::min(P - 1, size_t((f[kPlanes[pl][0]] + half) * scale));
                        const size_t iy = std::min(P - 1, size_t((f[kPlanes[pl][1]] + half) * scale));
                        im[(size_t(pl) * P + iy) * P + ix] += wgt;
                    }
                }
                t.img_n[i] = h.glen;
                t.img_half[i] = half;
            });
        }
        if (!error.empty()) throw std::runtime_error(error);
        batch.clear();
    };
    try {
        std::map<int64_t, std::vector<std::pair<size_t, size_t>>, std::greater<int64_t>> at_snap;
        for (size_t w = 0; w < tracks.size(); w++)
            for (size_t i = 0; i < tracks[w].snap.size(); i++) at_snap[tracks[w].snap[i]].push_back({w, i});
        int64_t bytes = 0;                                // what the batch holds while it is measured
        for (const auto& [s, list] : at_snap) {
            std::vector<int64_t> sids;
            for (const auto& [w, i] : list) sids.push_back(tracks[w].subfind_id[i]);
            std::vector<std::pair<int64_t, int64_t>> ranges, granges;
            try {
                const Span span(stages, "particle ranges");
                ranges = subhalo_particle_ranges(root, s, sids, P ? &granges : nullptr);
            } catch (const DataMissing&) {
                for (const auto& [w, i] : list) tracks[w].shape_missing[i] = 1;
                continue;
            }
            std::unique_ptr<SnapshotParticles> parts;
            bool no_parts = false;
            std::map<std::pair<int64_t, int64_t>, std::shared_ptr<const SnapshotParticles::Stored>> held;
            auto read = [&](int64_t off, int64_t len) {   // (satellites of one group share its particles)
                auto& x = held[{off, len}];
                if (!x) {
                    x = std::make_shared<const SnapshotParticles::Stored>(parts->stored_coordinates(off, len));
                    bytes += int64_t(x->f.size() * sizeof(float) + x->d.size() * sizeof(double));
                }
                return x;
            };
            for (size_t q = 0; q < list.size(); q++) {
                Track& t = tracks[list[q].first];
                const size_t i = list[q].second;
                HaloParticles h;
                h.track = list[q].first;
                h.at = i;
                std::tie(h.off, h.len) = ranges[q];
                if (h.len == 0) continue;                 // no particles: too few for a tensor
                if (no_parts) {
                    t.shape_missing[i] = 1;
                    continue;
                }
                h.step = h.len > max_particles ? h.len / max_particles + 1 : 1;
                const int64_t used = (h.len - 1) / h.step + 1;
                const Span span(stages, "particles read");
                try {
                    if (!parts) parts = std::make_unique<SnapshotParticles>(snapdir_path(sim, int(s)), s);
                    h.factor = parts->factor();
                    if (P && used >= kMinShapeParticles) {     // its group's particles, its own among them
                        const auto [goff, glen] = granges[q];
                        if (goff <= h.off && h.off + h.len <= goff + glen) {
                            try {
                                h.x = read(goff, glen);
                                h.goff = h.first = goff;
                                h.glen = glen;
                                h.gstep = glen > max_particles ? glen / max_particles + 1 : 1;
                            } catch (const DataMissing&) {     // (the group ends in a chunk that is not there: no image)
                            }
                        }
                    }
                    if (!h.x) {
                        h.x = read(h.off, h.len);
                        h.first = h.off;
                    }
                } catch (const DataMissing&) {
                    if (!parts) no_parts = true;
                    t.shape_missing[i] = 1;
                    continue;
                }
                if (used < kMinShapeParticles) continue;
                bytes += used * int64_t(4 * sizeof(double));   // (its offsets)
                batch.push_back(std::move(h));
                if (bytes < kBatchBytes) continue;
                held.clear();
                measure_batch();
                bytes = 0;
            }
        }
        measure_batch();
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

    // the environment: a snapshot's grid read here and by the additions below, one right after the other (from the disk once)
    using Points = std::vector<std::pair<size_t, size_t>>;
    const bool additions = (n_env || tidal || voids) && !tracks.empty();
    std::vector<int64_t> sampled, skipped;
    std::map<int64_t, Points, std::greater<int64_t>> branch_at;
    for (size_t w = 0; w < tracks.size(); w++)
        for (size_t i = 0; i < tracks[w].snap.size(); i++) branch_at[tracks[w].snap[i]].push_back({w, i});
    EnvOptions eo;
    eo.method = method;
    eo.prefix = prefix;
    eo.averaged = !raw;
    if (!no_env)
        for (Track& t : tracks) t.env_density.assign(t.snap.size(), std::nan(""));
    auto sample = [&](int64_t s, const Points& list) {
        std::vector<std::array<double, 3>> pos;
        for (const auto& [w, i] : list) pos.push_back(tracks[w].pos[i]);
        std::vector<double> got;
        const Span span(stages, "environment density");
        if (!sample_environment(snapdir_path(sim, int(s)), root, s, pos, eo, got)) return skipped.push_back(s);
        sampled.push_back(s);
        for (size_t q = 0; q < list.size(); q++) tracks[list[q].first].env_density[list[q].second] = got[q];
    };
    if (!no_env && !additions) {
        try {
            for (const auto& [s, list] : branch_at) sample(s, list);
        } catch (const std::exception& e) {
            say(std::string("lamina halos: ") + e.what());
            return 1;
        }
    }

    // the additions: the smoothed density, the tidal frame and the nearest void, one grid set per snapshot
    std::vector<int64_t> x_sampled, x_skipped, x_coarsen;
    std::vector<std::string> x_void_files;
    std::string alignment_shape = shape_iter ? "iterative" : "mass tensor";
    if (additions) {
        CatalogueOptions co;
        co.smooth_mpc = void_smooth;
        co.cache_dir = void_cache;
        co.footprint = void_footprint;
        co.gate = void_gate;
        InputOverrides ov;
        ov.estimator = method == "auto" ? "" : method;
        // per snapshot: the branch points, then the merger trees' nodes
        std::map<int64_t, std::pair<Points, Points>, std::greater<int64_t>> at_snap;
        for (size_t w = 0; w < tracks.size(); w++) {
            for (size_t i = 0; i < tracks[w].snap.size(); i++) at_snap[tracks[w].snap[i]].first.push_back({w, i});
            for (size_t i = 0; i < tracks[w].tr_snap.size(); i++) at_snap[tracks[w].tr_snap[i]].second.push_back({w, i});
        }
        for (const auto& [s, both] : at_snap) {
            const Points& list = both.first;
            const Points& tlist = both.second;
            if (!no_env && !list.empty()) {
                try {
                    sample(s, list);
                } catch (const std::exception& e) {
                    say(std::string("lamina halos: ") + e.what());
                    return 1;
                }
            }
            std::string where = snapdir_path(sim, int(s));
            if (!prefix.empty()) {
                std::string p = prefix;
                while (!p.empty() && p.back() == '.') p.pop_back();
                where = (fs::path(where) / p).generic_string();
            }
            OutputInput in;
            try {
                in = find_output(where, ov);
            } catch (const std::exception&) {
                x_skipped.push_back(s);
                continue;
            }
            if (in.kind != "grids" || in.dim != 3 || !in.frame.periodic || !in.box_known) {
                x_skipped.push_back(s);
                continue;
            }
            const double box = in.full_box_mpc;
            std::vector<std::array<double, 3>> pos;
            auto put_pos = [&](const std::array<double, 3>& x) {
                std::array<double, 3> p;
                for (int a = 0; a < 3; a++) {
                    double f = std::fmod(x[size_t(a)] / box_h, 1.0);
                    if (f < 0) f += 1.0;
                    p[size_t(a)] = f * box;
                }
                pos.push_back(p);
            };
            for (const auto& [w, i] : list) put_pos(tracks[w].pos[i]);
            for (const auto& [w, i] : tlist) put_pos(tracks[w].tr_pos[i]);
            const size_t m = pos.size(), mb = list.size();
            std::vector<double> sm(m * n_env), void_x, void_r, void_xi;
            std::vector<int64_t> void_row;
            TidalFrame tf;
            std::string vfile;
            int64_t coarsen = 1;
            try {
                // (the blocks of the transforms of the whole grid this was once done with: the grid of a table stays
                // the same)
                const int ks = n_env ? blocks_that_fit(in, co, 16.0) : 1, kt = tidal ? blocks_that_fit(in, co, 24.0) : 1;
                if (!ks) throw std::runtime_error("the smoothing does not fit in 60% of the RAM");
                if (!kt) throw std::runtime_error("the tidal tensor does not fit in 60% of the RAM");
                coarsen = std::max(ks, kt);
                if (n_env || tidal) {
                    const Span span(stages, "additions: smoothed density and tidal tensor");
                    const bool both = n_env && tidal && ks == kt;
                    DensityEnvironment de;
                    if (n_env) de = density_environment(in, ks, box, env_smooth, both ? tidal_smooth : 0.0, pos);
                    if (tidal && !both) de.tidal = density_environment(in, kt, box, {}, tidal_smooth, pos).tidal;
                    for (size_t r = 0; r < n_env; r++)
                        for (size_t q = 0; q < m; q++) sm[q * n_env + r] = de.smooth[r][q];
                    tf = std::move(de.tidal);
                }
                if (voids) {
                    const Span span(stages, "additions: voids");
                    const CatalogueResult cr = catalogue_for(in, co, "lamina halos", say);
                    const VoidSpheres vs = void_spheres(cr.cat, box, void_sample, void_radius, void_definition, false, 1.0);
                    std::vector<int64_t> idx;
                    nearest_voids(vs, pos, box, idx, void_x);
                    // inside a void: within its underdense interior (R_v where the mean density inside reaches 0.2
                    // of the cosmic mean); the crossing radius takes in the walls, and its spheres fill the box
                    std::vector<int64_t> idx_i;
                    nearest_voids(void_spheres(cr.cat, box, void_sample, "r_v", "delta08", false, 1.0), pos, box, idx_i,
                                  void_xi);
                    void_row.assign(m, -1);
                    void_r.assign(m, std::nan(""));
                    for (size_t q = 0; q < m; q++)
                        if (idx[q] >= 0) {
                            void_row[q] = int64_t(vs.rows[size_t(idx[q])]);
                            void_r[q] = vs.r[size_t(idx[q])];
                        }
                    vfile = cr.file;
                }
            } catch (const std::exception& e) {
                say("  snapshot " + std::to_string(s) + ": " + e.what() + " -> no environment additions there");
                x_skipped.push_back(s);
                continue;
            }
            x_sampled.push_back(s);
            x_coarsen.push_back(coarsen);
            x_void_files.push_back(vfile);
            for (size_t q = mb; q < m; q++) {               // the tree nodes
                Track& t = tracks[tlist[q - mb].first];
                const size_t i = tlist[q - mb].second;
                for (size_t r = 0; r < n_env; r++) t.tr_env[i * n_env + r] = sm[q * n_env + r];
                if (tidal) t.tr_web[i] = int8_t(web_class(&tf.ev[q * 3], lambda_th));
                if (voids) t.tr_void_x[i] = void_x[q];
            }
            for (size_t q = 0; q < mb; q++) {
                Track& t = tracks[list[q].first];
                const size_t i = list[q].second;
                for (size_t r = 0; r < n_env; r++) t.env_smooth[i * n_env + r] = sm[q * n_env + r];
                if (tidal) {
                    for (int k = 0; k < 3; k++) t.tidal_ev[i * 3 + size_t(k)] = tf.ev[q * 3 + size_t(k)];
                    for (int k = 0; k < 9; k++) t.tidal_vec[i * 9 + size_t(k)] = tf.evec[q * 9 + size_t(k)];
                    t.web[i] = int8_t(web_class(&tf.ev[q * 3], lambda_th));
                }
                if (voids) {
                    t.void_x[i] = void_x[q];
                    t.void_xi[i] = void_xi[q];
                    t.void_r[i] = void_r[q];
                    t.void_row[i] = void_row[q];
                }
            }
        }
        // the spin and the shape's major and minor axes against the tidal axes
        if (tidal)
            for (Track& t : tracks)
                for (size_t i = 0; i < t.snap.size(); i++) {
                    if (!std::isfinite(t.tidal_ev[i * 3])) continue;
                    const double* maj = nullptr;
                    const double* mnr = nullptr;
                    if (shape_iter ? std::isfinite(t.it_q[i]) : bool(t.has_shape[i])) {
                        const auto& ax = shape_iter ? t.it_axes[i] : t.axes_all[i];
                        maj = ax[0].data();
                        mnr = ax[2].data();
                    }
                    for (size_t k = 0; k < 3; k++) {
                        const double* e = &t.tidal_vec[(i * 3 + k) * 3];
                        t.spin_tidal[i * 3 + k] = abs_cos(t.spin[i].data(), e);
                        if (maj) {
                            t.major_tidal[i * 3 + k] = abs_cos(maj, e);
                            t.minor_tidal[i * 3 + k] = abs_cos(mnr, e);
                        }
                    }
                }
    }
    if (!no_env && !tracks.empty()) {
        if (!sampled.empty())
            say("  environment sampled at " + std::to_string(sampled.size()) + " snapshots (" +
                std::to_string(sampled.back()) + ".." + std::to_string(sampled.front()) + ")");
        if (!skipped.empty())
            say("  no field grids at " + std::to_string(skipped.size()) +
                " snapshots -> environment NaN there (e.g. " + pylist(skipped, 6) + "...)");
        if (sampled.empty())
            say("lamina halos: WARNING: no field grids at any of the halos' snapshots: every environment column is NaN "
                "(the snapshot folders hold no ps_output.* / output.* or sized ps_output1024.* set; --prefix names one)");
    }
    if (additions) {
        if (!x_sampled.empty())
            say("  environment additions at " + std::to_string(x_sampled.size()) + " snapshots (" +
                std::to_string(x_sampled.back()) + ".." + std::to_string(x_sampled.front()) + ")");
        if (!x_skipped.empty())
            say("  no grid set at " + std::to_string(x_skipped.size()) + " snapshots -> environment additions NaN there");
    }

    // the directions in the frame: the shape's major and minor axes (as the alignments take them), the spin, the tidal
    // e_1 and e_3; an axis has no sign, so each keeps the side of the later snapshot's
    if (P || nr)
        for (Track& t : tracks) {
            const size_t n = t.snap.size();
            double prev[5][3] = {};
            bool have[5] = {};
            for (size_t i = 0; i < n; i++) {
                const double* v[5] = {nullptr, nullptr, t.spin[i].data(), nullptr, nullptr};
                if (shape_iter ? std::isfinite(t.it_q[i]) : bool(t.has_shape[i])) {
                    const auto& ax = shape_iter ? t.it_axes[i] : t.axes_all[i];
                    v[0] = ax[0].data();
                    v[1] = ax[2].data();
                }
                if (tidal && std::isfinite(t.tidal_ev[i * 3])) {
                    v[3] = &t.tidal_vec[i * 9];
                    v[4] = &t.tidal_vec[i * 9 + 6];
                }
                for (int k = 0; k < 5; k++) {
                    if (!v[k]) continue;
                    double f[3], nn = 0;
                    for (int b = 0; b < 3; b++) {
                        f[b] = t.frame[size_t(b)][0] * v[k][0] + t.frame[size_t(b)][1] * v[k][1] + t.frame[size_t(b)][2] * v[k][2];
                        nn += f[b] * f[b];
                    }
                    if (!(nn > 0) || !std::isfinite(nn)) continue;
                    nn = std::sqrt(nn);
                    double dot = 0;
                    for (int b = 0; b < 3; b++) {
                        f[b] /= nn;
                        dot += f[b] * prev[k][b];
                    }
                    if (k != 2 && have[k] && dot < 0)
                        for (double& x : f) x = -x;
                    for (int b = 0; b < 3; b++) {
                        t.dirs[i * 15 + size_t(3 * k + b)] = f[b];
                        prev[k][b] = f[b];
                    }
                    have[k] = true;
                }
            }
        }

    // the table
    try {
        const Span span(stages, "table");
        std::string tree_cosmo_source;                     // the cosmology of the tree's cosmic times
        const theory::Cosmo tree_cosmo = tree ? theory::snapshot_cosmology(snapdir_path(sim, int(start_snap)), &tree_cosmo_source)
                                              : theory::Cosmo{};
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
            }
            if (n_env) tw.f64(pre + "env_smooth", t.env_smooth, {n, hsize_t(n_env)});
            if (tidal) {
                tw.f64(pre + "tidal_eigenvalues", t.tidal_ev, {n, 3});
                tw.f64(pre + "tidal_axes", t.tidal_vec, {n, 3, 3});
                tw.i8(pre + "web_class", t.web);
                tw.f64(pre + "spin_tidal_cos", t.spin_tidal, {n, 3});
                tw.f64(pre + "major_tidal_cos", t.major_tidal, {n, 3});
                tw.f64(pre + "minor_tidal_cos", t.minor_tidal, {n, 3});
            }
            if (voids) {
                tw.f64(pre + "void_x", t.void_x);
                tw.f64(pre + "void_r_mpc", t.void_r);
                tw.i64(pre + "void_row", t.void_row);
                tw.f64(pre + "void_x_interior", t.void_xi);
                std::vector<uint8_t> inside(t.void_xi.size());
                for (size_t i = 0; i < inside.size(); i++) inside[i] = t.void_xi[i] < 1.0;
                tw.u8(pre + "in_void", inside);
            }
            if (shape_iter) {
                std::vector<double> ax, major(t.it_major), r0(t.it_r0);
                for (const auto& a3 : t.it_axes)
                    for (const auto& v : a3) ax.insert(ax.end(), v.begin(), v.end());
                for (double& x : major) x /= hubble;            // ckpc
                for (double& x : r0) x /= hubble;
                tw.f64(pre + "it_b_over_a", t.it_q);
                tw.f64(pre + "it_c_over_a", t.it_s);
                tw.f64(pre + "it_triaxiality", t.it_triax);
                tw.f64(pre + "it_axes", ax, {n, 3, 3});
                tw.f64(pre + "it_major_ckpc", major);
                tw.f64(pre + "it_r0_ckpc", r0);
                tw.i64(pre + "it_n_used", t.it_n);
                tw.i64(pre + "it_iterations", t.it_iter);
                tw.u8(pre + "it_converged", t.it_conv);
            }
            if (n_env || tidal || voids || shape_iter) {      // the mass tensor's axes, for the figures
                std::vector<double> ax;
                for (const auto& a3 : t.axes_all)
                    for (const auto& v : a3) ax.insert(ax.end(), v.begin(), v.end());
                tw.f64(pre + "shape_axes", ax, {n, 3, 3});
                std::vector<double> sp;
                for (const auto& v : t.spin) sp.insert(sp.end(), v.begin(), v.end());
                tw.f64(pre + "spin", sp, {n, 3});
            }
            if (P || nr) {                                    // the evolution in the fixed frame
                std::vector<double> fr;
                for (const auto& v : t.frame) fr.insert(fr.end(), v.begin(), v.end());
                tw.f64(pre + "frame", fr, {3, 3});
                tw.attr(pre + "frame_snap", t.frame_snap);
                tw.attr(pre + "frame_source", t.frame_snap >= 0 ? t.frame_source : std::string("box"));
                tw.f64(pre + "frame_dirs", t.dirs, {n, 5, 3});
            }
            if (nr) {
                const hsize_t R = hsize_t(nr);
                std::vector<double> major(t.sr_major);
                for (double& x : major) x /= hubble;            // ckpc
                tw.f64(pre + "sr_b_over_a", t.sr_q, {n, R});
                tw.f64(pre + "sr_c_over_a", t.sr_s, {n, R});
                tw.f64(pre + "sr_major_ckpc", major, {n, R});
                tw.f64(pre + "sr_axes", t.sr_axes, {n, R, 3, 3});
                // each radius's major axis against the largest radius's (the twist of the halo from inside out)
                const size_t out_r = size_t(std::max_element(shape_radii.begin(), shape_radii.end()) - shape_radii.begin());
                std::vector<double> twist(size_t(n) * nr, std::nan(""));
                for (size_t i = 0; i < size_t(n); i++)
                    for (size_t r = 0; r < nr; r++)
                        if (std::isfinite(t.sr_q[i * nr + r]) && std::isfinite(t.sr_q[i * nr + out_r]))
                            twist[i * nr + r] = abs_cos(&t.sr_axes[(i * nr + r) * 9], &t.sr_axes[(i * nr + out_r) * 9]);
                tw.f64(pre + "sr_major_cos", twist, {n, R});
                tw.i64(pre + "sr_n_used", t.sr_n, {n, R});
                tw.u8(pre + "sr_converged", t.sr_conv, {n, R});
                std::vector<double> rc(t.r_conv);
                for (double& x : rc) x /= hubble;               // ckpc
                tw.f64(pre + "r_conv_ckpc", rc);
            }
            if (P) {
                tw.f32(pre + "image", t.img, {n, 3, hsize_t(P), hsize_t(P)});
                tw.i64(pre + "image_n", t.img_n);
                tw.f64(pre + "image_half_ckpc_h", t.img_half);
                if (nr) tw.f64(pre + "sr_shadow_ckpc_h", t.sr_ell, {n, hsize_t(nr), 3, 3});
                if (shape_iter) tw.f64(pre + "it_shadow_ckpc_h", t.it_ell, {n, 3, 3});
            }
            if (tree) {
                const hsize_t T = hsize_t(t.tr_snap.size());
                std::vector<double> tp;
                for (const auto& x : t.tr_pos) tp.insert(tp.end(), x.begin(), x.end());
                tw.i64(pre + "tree_snap", t.tr_snap);
                tw.f64(pre + "tree_redshift", t.tr_redshift);
                std::vector<double> tt(t.tr_redshift.size(), std::nan(""));   // cosmic time: the diagram's axis
                std::map<int64_t, double> at;                                 // once a snapshot
                for (size_t q = 0; q < tt.size(); q++) {
                    if (!std::isfinite(t.tr_redshift[q])) continue;
                    const auto [it, fresh] = at.emplace(t.tr_snap[q], 0.0);
                    if (fresh) it->second = cosmic_time_gyr(1.0 / (1.0 + t.tr_redshift[q]), tree_cosmo);
                    tt[q] = it->second;
                }
                tw.f64(pre + "tree_time_gyr", tt);
                tw.i64(pre + "tree_desc", t.tr_desc);
                tw.i64(pre + "tree_subfind", t.tr_subfind);
                tw.f64(pre + "tree_row", t.tr_y);
                put(pre + "tree_mass_msun", t.tr_mass, t.mass32);
                tw.u8(pre + "tree_main", t.tr_main);
                tw.f64(pre + "tree_pos_ckpc_h", tp, {T, 3});
                if (n_env) tw.f64(pre + "tree_env_smooth", t.tr_env, {T, hsize_t(n_env)});
                if (tidal) tw.i8(pre + "tree_web_class", t.tr_web);
                if (voids) tw.f64(pre + "tree_void_x", t.tr_void_x);
            }
        }
        if (n_env || tidal || voids) {
            tw.i64("extras_sampled_snaps", x_sampled);
            tw.i64("extras_skipped_snaps", x_skipped);
            tw.i64("extras_coarsen", x_coarsen);
            if (voids) tw.strings("void_catalogues", x_void_files);
        }
        if (n_env) tw.f64("env_smooth_mpc", env_smooth);
        tw.attr("tidal_smooth_mpc", tidal_smooth);
        tw.attr("lambda_th", lambda_th);
        tw.attr("voids", voids);
        if (voids) {
            tw.attr("void_smooth_mpc", void_smooth);
            tw.attr("void_sample", void_sample);
            tw.attr("void_radius", void_radius);
            tw.attr("void_definition", void_definition);
            tw.attr("void_gate", void_gate);
            tw.attr("void_footprint", int64_t(void_footprint));
        }
        tw.attr("shape_iterative", shape_iter);
        if (shape_iter || nr) {
            tw.attr("shape_keep", shape_keep);
            tw.attr("shape_weight", shape_weight);
            tw.attr("shape_min_particles", shape_min_particles);
            tw.attr("shape_tol", shape_tol);
            tw.attr("shape_max_iter", int64_t(shape_max_iter));
        }
        if (nr) {
            tw.attr("shape_region", shape_region);
            tw.attr("shape_shell_dex", shape_shell_dex);
        }
        if (tidal) tw.attr("alignment_shape", alignment_shape);
        if (nr) tw.f64("shape_radii", shape_radii);
        tw.attr("images", int64_t(images));
        if (P) {
            tw.attr("image_extent", image_extent);
            tw.attr("image_scale", image_scale);
            tw.strings("image_planes", {"major-intermediate", "major-minor", "intermediate-minor"});
        }
        tw.attr("tree", tree);
        if (tree) tw.attr("tree_cosmology", tree_cosmo_source);
        if (tree) {
            tw.attr("tree_min_ratio", tree_min_ratio);
            tw.attr("tree_max_nodes", tree_max_nodes);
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
