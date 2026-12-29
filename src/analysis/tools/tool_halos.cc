// lamina halos: the numbers plot_halo_tracking.py drew -- (sub)halos followed back along their SubLink main-progenitor
// branch from --start-snap: their size (mass, half-mass radius, R200c of a FoF central), the shape and orientation of
// their member particles where the group catalogue and the snapshot chunks are on disk (the mass tensor, its axis
// ratios, triaxiality and the major axis against the latest snapshot's), the spin direction against the latest, the
// mergers onto the branch (a secondary progenitor's largest past mass against the branch's mass at that snapshot,
// Rodriguez-Gomez et al. 2015) and the field environment at the halo from each snapshot's DTFE / PS-DTFE grids
// (rho / rho_bar trilinear).
//
// Besides, off unless asked (the GUI's figure set asks): the density smoothed on given scales at the halo
// (--env-smooth), the tidal tensor there with its eigen-frame, web class and the spin and shape axes against it
// (--tidal-smooth), the nearest void of each snapshot's catalogue in its radius (--voids), and the shape by the
// iterative reduced inertia tensor within R200c (--shape-iterative), at every snapshot of the branch with grids
// (particles).
//
// The arithmetic is numpy's: float32 tree columns stay float32, the mass tensor is summed particle by particle, the
// density divided by its own float32 mean. The eigenvectors come from GSL instead of LAPACK (agreement to rounding).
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

#include "../../posix_compat.h"
#include <omp.h>

#include "../base/cli.h"
#include "../grids/fieldset.h"
#include "../grids/grid_input.h"
#include "../halos/groupcat.h"
#include "../base/h5util.h"
#include "../halos/halo_env.h"
#include "../base/numpy_ops.h"
#include "../grids/shells.h"
#include "../grids/spectral.h"
#include "../halos/splashback.h"
#include "../grids/stage_sums.h"
#include "../halos/sublink.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../voids/void_source.h"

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

// |cos| of the angle between v and w, NaN when either has no length; float32 vectors in float32 (as numpy's float32 dot
// and norm), else double.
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
    std::vector<std::string> lines;               // what is said about it, in order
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

// The main progenitor branch from 'start' within the rows R; false when it leaves them.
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

// a snapshot's redshift, NaN where the table lacks it
double redshift_at(const std::map<int64_t, double>& ztab, int64_t snap) {
    const auto z = ztab.find(snap);
    return z != ztab.end() ? z->second : std::nan("");
}

// The mergers onto the main branch from 'row' within the rows R, each by the secondary's largest past mass against the
// branch's mass at that snapshot; false when a link leaves them.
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
                ev.m_redshift.push_back(redshift_at(ztab, sn));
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

// The density (rho / rho_bar, trilinear) of a snapshot's grids at the positions 'pos' (ckpc/h): false when the snapshot
// has no grid set, box or grid size (the snapshot is skipped); a field it lacks stays NaN.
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
    } catch (const std::exception&) {   // a grid that is no n^3 grid
        return false;
    }
    out = std::move(got);
    return true;
}

// The hubble parameter and box (ckpc/h) of the run: the start snapshot's group catalogue header, else the first raw
// (else merged) snapshot file of any snapshot folder.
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
    const double hubble = h5::need_value(f, "HubbleParam");
    double box = h5::attr_doubles(h, "BoxSize").at(0);
    if (pick[0].second.find("combined") != std::string::npos) box *= hubble;   // h-free ckpc -> ckpc/h
    return {hubble, box};
}

// ------------------------------------------------------------------ the options
struct Options {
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
    bool tidal() const { return tidal_smooth > 0; }
    bool additions() const { return !env_smooth.empty() || tidal() || voids; }
    size_t pixels() const { return size_t(images); }
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina halos --sim SIM [--start-snap S] [--subhalos ID ...] -o TABLE.h5 [options]\n\n"
        "(Sub)halos followed back along their main branches: size, shape, spin, mergers and surroundings at every snapshot. "
        "Reads the merger trees, group catalogues, snapshot chunks and grids of the simulation.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("sim", po::value(&o.sim), "the simulation (default: LAMINA_SIM)")
        ("data-root", po::value(&o.data_root), "the folder that holds the simulations (default: LAMINA_DATA_ROOT)")
        ("start-snap", po::value(&o.start_snap), "the snapshot the subhalos are chosen at (default 99)")
        ("subhalos", po::value(&o.subhalos)->multitoken(), "SubfindIDs at --start-snap to track (default: the --n-halos most massive FoF "
                                                           "centrals)")
        ("n-halos", po::value(&o.n_halos), "without --subhalos: track the N most massive centrals (default 5)")
        ("min-ratio", po::value(&o.min_ratio), "the smallest secondary/main mass ratio a merger counts with (default 0.1)")
        ("max-particles", po::value(&o.max_particles), "a shape from every k-th particle above this many (default 2000000)")
        ("no-environment", po::bool_switch(&o.no_env), "do not sample the grids")
        ("estimator", po::value(&o.method), "the grid set's estimator: auto (default), ps or dtfe")
        ("prefix", po::value(&o.prefix), "another grid set (its file prefix, e.g. ps_caustic)")
        ("raw", po::bool_switch(&o.raw), "the unaveraged grids")
        ("out,o", po::value(&o.out), "the table to write (HDF5)")
        ("threads", po::value(&o.threads), "threads (default: all cores)");
    po::options_description more("Beside the tracker's numbers (each off unless given)");
    more.add_options()
        ("env-smooth", po::value(&o.env_smooth)->multitoken(), "the density at the halo, smoothed over each of these radii in Mpc")
        ("tidal-smooth", po::value(&o.tidal_smooth), "the tidal tensor at the halo, smoothed over this radius in Mpc (default 0: "
                                                     "none)")
        ("lambda-th", po::value(&o.lambda_th), "the web class's eigenvalue threshold (default 0)")
        ("voids", po::bool_switch(&o.voids), "the nearest void of each snapshot's catalogue (built where there is none)")
        ("void-smooth-mpc", po::value(&o.void_smooth), "the catalogue's smoothing in Mpc (default: as lamina voids)")
        ("void-footprint", po::value(&o.void_footprint), "the catalogue's minima window in cells (odd; default: as lamina voids)")
        ("void-gate", po::value(&o.void_gate), "none (default): voids of any size; ellipsoid: without the largest")
        ("void-sample", po::value(&o.void_sample), "resolved (default) or deep voids")
        ("void-radius", po::value(&o.void_radius), "r_v (default) or r_eff")
        ("void-definition", po::value(&o.void_definition), "which R_v: crossing (default), delta08 or ridge")
        ("void-cache-dir", po::value(&o.void_cache), "write void catalogues here (default: beside the grids when writable)")
        ("shape-iterative", po::bool_switch(&o.shape_iter), "also the iterative shape inside R200c (Allgood et al. 2006; Zemp et "
                                                            "al. 2011)")
        ("shape-weight", po::value(&o.shape_weight), "the shape tensor: unweighted (default) or reduced (weights 1 / r^2)")
        ("shape-keep", po::value(&o.shape_keep), "what an iterative ellipsoid keeps: major (its long semi-axis, default) or volume")
        ("shape-min-particles", po::value(&o.shape_min_particles), "the least particles in an iterative shape's region (default "
                                                                   "300)")
        ("shape-region", po::value(&o.shape_region), "--shape-radii: shell (default, the local shape) or enclosed (the whole "
                                                     "ellipsoid)")
        ("shape-shell-dex", po::value(&o.shape_shell_dex), "the shells' width in log10 of the ellipsoidal radius (default 0.1)")
        ("shape-tol", po::value(&o.shape_tol), "converged when q and s change by less than this (default 0.001)")
        ("shape-max-iter", po::value(&o.shape_max_iter), "at most this many iterations (default 100)")
        ("shape-radii", po::value(&o.shape_radii)->multitoken(), "also the iterative shape at these fractions of R200c, at every "
                                                                 "snapshot")
        ("images", po::value(&o.images), "images of the halo's particles, three projections of this many pixels (default 0: none)")
        ("image-extent", po::value(&o.image_extent), "the images' half-width in R200c (default 1.5)")
        ("image-scale", po::value(&o.image_scale), "r200c (default): each image in its own snapshot's R200c; fixed: all in the "
                                                   "last one's")
        ("tree", po::bool_switch(&o.tree), "the whole merger tree, laid out for a diagram")
        ("tree-min-ratio", po::value(&o.tree_min_ratio), "leave out branches that stay below this fraction of the halo's mass "
                                                         "(default 0.001)")
        ("tree-max-nodes", po::value(&o.tree_max_nodes), "at most this many nodes per tree, the most massive branches (default "
                                                         "20000)");
    opts.add(more);
    return opts;
}

// why the options cannot be taken; "" when they can
std::string problem_of(const Options& o) {
    if (o.out.empty()) return "give -o <table.h5> ('lamina halos --help')";
    if (o.method != "auto" && o.method != "ps" && o.method != "dtfe") return "--estimator is auto, ps or dtfe";
    if (o.n_halos < 0 || o.max_particles < 1) return "--n-halos and --max-particles must be positive";
    for (double r : o.env_smooth)
        if (!(r >= 0) || !std::isfinite(r)) return "--env-smooth takes radii >= 0 in Mpc";
    if (!(o.tidal_smooth >= 0) || !std::isfinite(o.lambda_th)) return "--tidal-smooth must be >= 0 and --lambda-th finite";
    if (o.void_sample != "resolved" && o.void_sample != "deep") return "--void-sample is resolved or deep";
    if (o.void_radius != "r_v" && o.void_radius != "r_eff") return "--void-radius is r_v or r_eff";
    if (o.void_definition != "crossing" && o.void_definition != "delta08" && o.void_definition != "ridge")
        return "--void-definition is crossing, delta08 or ridge";
    if (!(o.void_smooth >= 0)) return "--void-smooth-mpc must be >= 0";
    if (o.void_gate != "ellipsoid" && o.void_gate != "none") return "--void-gate is none or ellipsoid";
    if (o.void_footprint < 0 || (o.void_footprint > 0 && o.void_footprint % 2 == 0)) return "--void-footprint takes an odd number of cells";
    if (o.shape_keep != "volume" && o.shape_keep != "major") return "--shape-keep is volume or major";
    if (o.shape_weight != "unweighted" && o.shape_weight != "reduced") return "--shape-weight is unweighted or reduced";
    if (o.shape_region != "shell" && o.shape_region != "enclosed") return "--shape-region is shell or enclosed";
    if (!(o.shape_shell_dex > 0) || !(o.shape_shell_dex <= 1)) return "--shape-shell-dex must be in (0, 1]";
    if (o.shape_min_particles < 10) return "--shape-min-particles must be at least 10";
    if (!(o.shape_tol > 0) || o.shape_max_iter < 1) return "--shape-tol must be positive, --shape-max-iter at least 1";
    for (double f : o.shape_radii)
        if (!(f > 0) || !std::isfinite(f)) return "--shape-radii takes positive fractions of R200c";
    if (o.images < 0 || o.images > 1024 || !(o.image_extent > 0)) return "--images takes 0 to 1024 pixels, --image-extent a positive size";
    if (o.image_scale != "r200c" && o.image_scale != "fixed") return "--image-scale is r200c or fixed";
    if (!(o.tree_min_ratio >= 0) || o.tree_max_nodes < 1) return "--tree-min-ratio must be >= 0, --tree-max-nodes at least 1";
    return "";
}

// ------------------------------------------------------------------ the branches
// the simulation's merger trees and header, and the subhalos to follow
struct Run {
    StageSums stages;                              // (LAMINA_TIMING=1)
    std::string sim, tree_dir;
    fs::path root;
    std::unique_ptr<SubLinkTrees> trees;
    double hubble = 0, box_h = 0;                  // the box: ckpc/h
    std::map<int64_t, double> ztab;
    std::vector<int64_t> subhalos;
};
using Span = StageSums::Span;

void open_run(const Options& o, Run& run) {
    const Span span(run.stages, "open");
    run.sim = require_sim(o.sim);
    run.root = sim_dir(run.sim);
    run.tree_dir = SubLinkTrees::find_dir(run.root.generic_string());
    run.trees = std::make_unique<SubLinkTrees>(run.tree_dir);
    say(run.sim + ": " + std::to_string(run.trees->paths().size()) + " SubLink chunks in " + run.tree_dir);
    run.ztab = redshift_table(run.root);
    std::tie(run.hubble, run.box_h) = run_header(run.root, o.start_snap, run.sim);
    run.subhalos = o.subhalos.empty() ? run.trees->subhalos_at(o.start_snap, o.n_halos) : o.subhalos;
    say("tracking " + std::to_string(run.subhalos.size()) + " subhalo(s) at snap " + std::to_string(o.start_snap) + ": " +
        pylist(run.subhalos));
}

// a tree's mass in Msun as numpy made it: a float32 column stays float32
double mass_msun(double m, bool f32, double hubble) {
    return f32 ? double(float(float(m) * 1e10f) / float(hubble)) : m * 1e10 / hubble;
}

// the columns of the branch's rows (B holds them)
void read_branch(const SubLinkTrees::Rows& B, const std::vector<int64_t>& rows, const Run& run, Track& t) {
    const auto& c_mass = B.at("SubhaloMass");
    const auto& c_rhalf = B.at("SubhaloHalfmassRad");
    const auto& c_r200 = B.at("Group_R_Crit200");
    const auto& c_spin = B.at("SubhaloSpin");
    const auto& c_pos = B.at("SubhaloPos");
    t.mass32 = c_mass.f32;
    t.r_half32 = c_rhalf.f32;
    t.r200c32 = c_r200.f32;
    t.spin32 = c_spin.f32;
    const double nan = std::nan(""), hubble = run.hubble;
    const float h32 = float(hubble);
    for (int64_t r : rows) {
        const size_t k = size_t(r - B.lo);
        const int64_t sn = B.at("SnapNum").i[k];
        t.snap.push_back(sn);
        t.redshift.push_back(redshift_at(run.ztab, sn));
        t.subfind_id.push_back(B.at("SubfindID").i[k]);
        const bool cen = B.at("FirstSubhaloInFOFGroupID").i[k] == B.at("SubhaloID").i[k];
        t.central.push_back(cen);
        // mass [Msun] and radii [ckpc] as numpy made them: float32 columns stay float32 (h in float32)
        const double rh = c_rhalf.f[k], r2 = cen ? c_r200.f[k] : nan;
        t.mass.push_back(mass_msun(c_mass.f[k], t.mass32, hubble));
        t.r_half.push_back(t.r_half32 ? double(float(rh) / h32) : rh / hubble);
        t.r200c.push_back(t.r200c32 ? double(float(r2) / h32) : r2 / hubble);
        t.pos.push_back({c_pos.f[3 * k], c_pos.f[3 * k + 1], c_pos.f[3 * k + 2]});
        t.r200_raw.push_back(cen && c_r200.f[k] > 0 ? c_r200.f[k] : nan);
        t.spin.push_back({c_spin.f[3 * k], c_spin.f[3 * k + 1], c_spin.f[3 * k + 2]});
    }
}

// room for what is measured at each of the branch's n snapshots
void make_room(const Options& o, size_t n, Track& t) {
    const double nan = std::nan("");
    const size_t n_env = o.env_smooth.size(), nr = o.shape_radii.size(), P = o.pixels();
    for (auto* v : {&t.b_over_a, &t.c_over_a, &t.triax, &t.major_cos}) v->assign(n, nan);
    t.axis0.assign(n, {nan, nan, nan});
    t.shape_done.assign(n, 0);
    t.has_shape.assign(n, 0);
    t.shape_missing.assign(n, 0);
    const std::array<double, 3> nan3{nan, nan, nan};
    t.axes_all.assign(n, {nan3, nan3, nan3});
    if (o.shape_iter) {
        for (auto* v : {&t.it_q, &t.it_s, &t.it_triax, &t.it_major, &t.it_r0}) v->assign(n, nan);
        t.it_axes.assign(n, {nan3, nan3, nan3});
        t.it_n.assign(n, 0);
        t.it_iter.assign(n, 0);
        t.it_conv.assign(n, 0);
    }
    t.env_smooth.assign(n * n_env, nan);
    if (o.tidal()) {
        t.tidal_ev.assign(n * 3, nan);
        t.tidal_vec.assign(n * 9, nan);
        t.web.assign(n, -1);
        for (auto* v : {&t.spin_tidal, &t.major_tidal, &t.minor_tidal}) v->assign(n * 3, nan);
    }
    if (o.voids) {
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
        if (o.shape_iter) t.it_ell.assign(n * 9, nan);
    }
    t.dirs.assign(n * 15, nan);
}

// each row's peak mass along its own main branch (progenitors are stored after their descendant): a branch is kept or
// dropped whole by it, so a halo stripped while it falls in still shows
std::vector<double> peak_masses(const SubLinkTrees::Rows& T) {
    const auto& sid = T.at("SubhaloID").i;
    const auto& fp = T.at("FirstProgenitorID").i;
    const auto& tm = T.at("SubhaloMass").f;
    auto at = [&](int64_t r) { return size_t(r - T.lo); };
    std::vector<double> peak(size_t(T.n));
    for (int64_t r = T.lo + T.n - 1; r >= T.lo; r--) {
        const size_t k = at(r);
        peak[k] = tm[k];
        if (fp[k] == -1) continue;
        const int64_t pr = r + (fp[k] - sid[k]);
        if (pr > r && T.holds(pr) && peak[at(pr)] > peak[k]) peak[k] = peak[at(pr)];
    }
    return peak;
}

// the tree's heaviest branches, with their descendants, to max_nodes nodes; 'peak' of each node's branch
void keep_heaviest(const std::vector<double>& peak, int64_t max_nodes, Track& t) {
    std::vector<size_t> order(t.tr_snap.size());
    for (size_t q = 0; q < order.size(); q++) order[q] = q;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return peak[a] > peak[b] || (peak[a] == peak[b] && t.tr_mass[a] > t.tr_mass[b]);
    });
    std::vector<uint8_t> keep(order.size(), 0);
    int64_t kept = 0;
    for (size_t q : order) {
        if (kept >= max_nodes) break;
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

// the whole tree below the node, depth first, first progenitor first
void read_tree(const Options& o, const Run& run, const SubLinkTrees::Node& node, Track& t) {
    const std::vector<std::string> tcols{"SubhaloID", "FirstProgenitorID", "NextProgenitorID", "SnapNum",
                                         "SubhaloMass", "SubhaloPos", "SubfindID"};
    const auto [tlo, tn] = run.trees->subtree_rows(node);
    const SubLinkTrees::Rows T = run.trees->read_rows(node.chunk, tlo, tn, tcols);
    const auto& sid = T.at("SubhaloID").i;
    const auto& fp = T.at("FirstProgenitorID").i;
    const auto& np = T.at("NextProgenitorID").i;
    const auto& sn = T.at("SnapNum").i;
    const auto& sfi = T.at("SubfindID").i;
    const auto& tm = T.at("SubhaloMass").f;
    const auto& tp = T.at("SubhaloPos").f;
    auto at = [&](int64_t r) { return size_t(r - T.lo); };
    const std::vector<double> peak = peak_masses(T);
    const double cut = o.tree_min_ratio * tm[at(node.row)];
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
        t.tr_redshift.push_back(redshift_at(run.ztab, sn[k]));
        t.tr_desc.push_back(it.desc);
        t.tr_subfind.push_back(sfi[k]);
        t.tr_lane.push_back(it.lane);
        t.tr_mass.push_back(mass_msun(tm[k], t.mass32, run.hubble));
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
    if (int64_t(t.tr_snap.size()) > o.tree_max_nodes) keep_heaviest(tr_peak, o.tree_max_nodes, t);
    t.tr_y = tree_layout(t.tr_snap, t.tr_desc, t.tr_lane);
    t.tr_env.assign(t.tr_snap.size() * o.env_smooth.size(), std::nan(""));
    t.tr_void_x.assign(t.tr_snap.size(), std::nan(""));
    t.tr_web.assign(t.tr_snap.size(), -1);
    t.lines.push_back("    merger tree: " + std::to_string(t.tr_snap.size()) + " nodes above " + fmt_g(o.tree_min_ratio) + " of its mass");
}

// one subhalo's branch, mergers and tree from its node; false (and why) without the branch's columns
bool follow(const Options& o, const Run& run, int64_t sf0, const SubLinkTrees::Node& node, Track& t, std::string& why) {
    const std::vector<std::string> walk_cols{"SubhaloID", "FirstProgenitorID", "NextProgenitorID", "SnapNum", "SubfindID", "SubhaloMass"};
    const std::vector<std::string> branch_cols{"SnapNum", "SubfindID", "SubhaloMass", "SubhaloPos", "SubhaloHalfmassRad",
                                               "SubhaloSpin", "Group_R_Crit200", "SubhaloID",
                                               "FirstSubhaloInFOFGroupID", "SubhaloGrNr"};
    const auto [lo, nrows] = run.trees->subtree_rows(node);
    SubLinkTrees::Rows W = run.trees->read_rows(node.chunk, lo, nrows, walk_cols);
    std::vector<int64_t> rows;
    t.subfind0 = sf0;
    if (!branch_rows(W, node.row, rows) || !mergers(W, node.row, o.min_ratio, run.ztab, t)) {
        // a link left the subtree LastProgenitorID gave: the whole chunk, as TreeSet reads it
        W = run.trees->read_rows(node.chunk, 0, run.trees->chunk_rows(node.chunk), walk_cols);
        if (!branch_rows(W, node.row, rows) || !mergers(W, node.row, o.min_ratio, run.ztab, t))
            throw std::runtime_error("a SubLink link leaves its tree (subhalo " + std::to_string(sf0) + ")");
    }
    const auto [rmin, rmax] = std::minmax_element(rows.begin(), rows.end());
    SubLinkTrees::Rows B;
    try {
        B = run.trees->read_rows(node.chunk, *rmin, *rmax - *rmin + 1, branch_cols);
    } catch (const std::runtime_error& e) {
        why = std::string("  ! ") + e.what();
        return false;
    }
    read_branch(B, rows, run, t);
    const size_t n = rows.size();
    t.lines.push_back("  subhalo " + std::to_string(sf0) + ": branch of " + std::to_string(n) + " snapshots (" +
                      std::to_string(t.snap.back()) + " .. " + std::to_string(t.snap.front()) + ")");
    make_room(o, n, t);
    for (size_t i = 0; i < n && !(t.r_ref > 0); i++) t.r_ref = t.r200_raw[i];   // the latest R200c
    if (o.tree) read_tree(o, run, node, t);
    return true;
}

// the subhalos' tracks; those not tracked, each with its line and its place among the asked
struct Followed {
    std::vector<Track> tracks;
    std::vector<int64_t> not_found;
    std::vector<std::pair<int64_t, std::string>> lost;
};

Followed follow_all(const Options& o, Run& run) {
    Followed f;
    const Span span(run.stages, "branches and trees");
    auto lose = [&](int64_t sf0, const std::string& line) {
        f.lost.emplace_back(int64_t(f.tracks.size()), line);
        f.not_found.push_back(sf0);
    };
    std::vector<int64_t> raw_ids;
    for (int64_t s : run.subhalos) raw_ids.push_back(o.start_snap * kSubLinkRawFactor + s);
    const auto nodes = run.trees->find(raw_ids);
    std::set<int64_t> seen;
    for (int64_t sf0 : run.subhalos) {
        if (!seen.insert(sf0).second) continue;              // the script kept one track per SubfindID
        const auto it = nodes.find(o.start_snap * kSubLinkRawFactor + sf0);
        if (it == nodes.end()) {
            lose(sf0, "  ! 'subhalo (snap=" + std::to_string(o.start_snap) + ", subfind=" + std::to_string(sf0) +
                          ") not in any SubLink tree of " + run.sim + " (too few particles to be tracked?)'");
            continue;
        }
        Track t;
        std::string why;
        if (follow(o, run, sf0, it->second, t, why)) f.tracks.push_back(std::move(t));
        else lose(sf0, why);
    }
    return f;
}

// ------------------------------------------------------------------ the shapes
// one halo's mass tensor and the radius its iterative shape begins at
void mass_tensor(HaloParticles& h, double box_h, bool convergence, Track& t) {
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
    if (convergence) t.r_conv[i] = power_convergence_radius(h.p, t.r200_raw[i], double(h.len) / double(h.p.size()));
}

// the iterative shape from R200c (a satellite: its farthest particle)
void shape_within_r200c(const HaloParticles& h, const ShapeSpec& spec, Track& t) {
    const size_t i = h.at;
    const IterShape it = iterative_shape(h.p, h.r0, spec);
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
}

// the iterative shape at the r-th fraction of it
void shape_at_radius(const HaloParticles& h, const ShapeSpec& spec, const std::vector<double>& radii, size_t r, Track& t) {
    const size_t k = h.at * radii.size() + r;
    const IterShape it = iterative_shape(h.p, radii[r] * h.r0, spec);
    t.sr_q[k] = it.q;
    t.sr_s[k] = it.s;
    t.sr_major[k] = it.major;
    for (int b = 0; b < 3; b++)
        for (int a = 0; a < 3; a++) t.sr_axes[k * 9 + size_t(3 * b + a)] = it.axes[b][a];
    t.sr_n[k] = it.n_used;
    t.sr_conv[k] = it.converged;
}

// the images' frame: the latest snapshot's shape axes (the iterative ones when measured), right-handed
void fix_frame(size_t i, bool iterative, Track& t) {
    if (t.frame_snap >= 0) return;
    const bool use_it = iterative && std::isfinite(t.it_q[i]);
    if (!use_it && !t.has_shape[i]) return;
    for (size_t b = 0; b < 2; b++)
        for (size_t a = 0; a < 3; a++) t.frame[b][a] = use_it ? t.it_axes[i][b][a] : t.axes_all[i][b][a];
    const auto& e0 = t.frame[0];
    const auto& e1 = t.frame[1];
    t.frame[2] = {e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0]};
    t.frame_snap = t.snap[i];
    t.frame_source = use_it ? "iterative" : "mass tensor";
}

// the ellipsoids' shadows on the frame's planes
void cast_shadows(size_t i, size_t nr, bool iterative, Track& t) {
    for (size_t r = 0; r < nr; r++) {
        const size_t k = i * nr + r;
        if (!std::isfinite(t.sr_q[k])) continue;
        const double L[3] = {t.sr_major[k], t.sr_major[k] * t.sr_q[k], t.sr_major[k] * t.sr_s[k]};
        double V[3][3];
        for (int c = 0; c < 3; c++)
            for (int a = 0; a < 3; a++) V[c][a] = t.sr_axes[k * 9 + size_t(3 * c + a)];
        shadows(L, V, t.frame, &t.sr_ell[k * 9]);
    }
    if (iterative && std::isfinite(t.it_q[i])) {
        const double L[3] = {t.it_major[i], t.it_major[i] * t.it_q[i], t.it_major[i] * t.it_s[i]};
        double V[3][3];
        for (int c = 0; c < 3; c++)
            for (int a = 0; a < 3; a++) V[c][a] = t.it_axes[i][size_t(c)][size_t(a)];
        shadows(L, V, t.frame, &t.it_ell[i * 9]);
    }
}

// the image: the FoF group's particles (a satellite: its host's) around the subhalo, in the frame
void draw_image(const Options& o, const HaloParticles& h, double box_h, Track& t) {
    const size_t i = h.at, P = o.pixels();
    const double half = o.image_extent * (o.image_scale == "fixed" && t.r_ref > 0 ? t.r_ref : h.r0);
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
}

// the shapes and images of a batch of halos, shared out over the threads
void measure_batch(const Options& o, Run& run, std::vector<HaloParticles>& batch, std::vector<Track>& tracks) {
    ShapeSpec it_spec;                             // the R200c ellipsoid
    it_spec.reduced = o.shape_weight == "reduced";
    it_spec.keep_volume = o.shape_keep == "volume";
    it_spec.tol = o.shape_tol;
    it_spec.max_iter = o.shape_max_iter;
    it_spec.min_particles = o.shape_min_particles;
    ShapeSpec sr_spec = it_spec;                   // the shape against radius
    sr_spec.shell = o.shape_region == "shell";
    sr_spec.shell_dex = o.shape_shell_dex;
    std::string error;                             // (an exception must not leave a parallel region)
    auto guarded = [&](auto&& work) {
        try {
            work();
        } catch (const std::exception& e) {
#pragma omp critical(lamina_halos)
            if (error.empty()) error = e.what();
        }
    };
    const size_t nb = batch.size(), nr = o.shape_radii.size();
    Span span(run.stages, "mass tensors and convergence radii");
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t b = 0; b < nb; b++)
        guarded([&] { mass_tensor(batch[b], run.box_h, nr > 0, tracks[batch[b].track]); });
    span.end();
    // the iterative shapes: within R200c, and against radius; the longest first
    struct Shape { size_t halo; int radius; };        // radius -1: within R200c
    std::vector<Shape> shapes;
    for (size_t b = 0; b < nb; b++)
        for (int r = o.shape_iter ? -1 : 0; r < int(nr); r++) shapes.push_back({b, r});
    std::stable_sort(shapes.begin(), shapes.end(), [&](const Shape& a, const Shape& b) {
        return batch[a.halo].p.size() > batch[b.halo].p.size();
    });
    Span iterating(run.stages, "iterative shapes");
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t q = 0; q < shapes.size(); q++)
        guarded([&] {
            const HaloParticles& h = batch[shapes[q].halo];
            if (shapes[q].radius < 0) shape_within_r200c(h, it_spec, tracks[h.track]);
            else shape_at_radius(h, sr_spec, o.shape_radii, size_t(shapes[q].radius), tracks[h.track]);
        });
    iterating.end();
    if (!error.empty()) throw std::runtime_error(error);
    const Span drawing(run.stages, "images");
    for (HaloParticles& h : batch) {               // (the later snapshots first)
        Track& t = tracks[h.track];
        fix_frame(h.at, o.shape_iter, t);
        h.p = HaloOffsets();
        h.draw = o.images && t.frame_snap >= 0;
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t b = 0; b < nb; b++) {
        if (!batch[b].draw) continue;
        guarded([&] {
            Track& t = tracks[batch[b].track];
            cast_shadows(batch[b].at, nr, o.shape_iter, t);
            draw_image(o, batch[b], run.box_h, t);
        });
    }
    if (!error.empty()) throw std::runtime_error(error);
    batch.clear();
}

// the shapes: the snapshots read one after another (HDF5 on this thread, a catalogue's lengths once for every halo
// there), as many at a time as fit in kBatchBytes, their halos then shared out over the threads
void measure_shapes(const Options& o, Run& run, std::vector<Track>& tracks) {
    std::vector<HaloParticles> batch;
    std::map<int64_t, std::vector<std::pair<size_t, size_t>>, std::greater<int64_t>> at_snap;
    for (size_t w = 0; w < tracks.size(); w++)
        for (size_t i = 0; i < tracks[w].snap.size(); i++) at_snap[tracks[w].snap[i]].push_back({w, i});
    int64_t bytes = 0;                                // what the batch holds while it is measured
    for (const auto& [s, list] : at_snap) {
        std::vector<int64_t> sids;
        for (const auto& [w, i] : list) sids.push_back(tracks[w].subfind_id[i]);
        std::vector<std::pair<int64_t, int64_t>> ranges, granges;
        try {
            const Span span(run.stages, "particle ranges");
            ranges = subhalo_particle_ranges(run.root, s, sids, o.images ? &granges : nullptr);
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
            h.step = h.len > o.max_particles ? h.len / o.max_particles + 1 : 1;
            const int64_t used = (h.len - 1) / h.step + 1;
            const Span span(run.stages, "particles read");
            try {
                if (!parts) parts = std::make_unique<SnapshotParticles>(snapdir_path(run.sim, int(s)), s);
                h.factor = parts->factor();
                if (o.images && used >= kMinShapeParticles) {     // its group's particles, its own among them
                    const auto [goff, glen] = granges[q];
                    if (goff <= h.off && h.off + h.len <= goff + glen) {
                        try {
                            h.x = read(goff, glen);
                            h.goff = h.first = goff;
                            h.glen = glen;
                            h.gstep = glen > o.max_particles ? glen / o.max_particles + 1 : 1;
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
            measure_batch(o, run, batch, tracks);
            bytes = 0;
        }
    }
    measure_batch(o, run, batch, tracks);
}

// each snapshot's axes against the latest one's, and what is said of the shapes and mergers
void compare_with_latest(double min_ratio, Track& t) {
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
void say_lines(const Followed& f) {
    size_t q = 0;
    for (size_t w = 0; w <= f.tracks.size(); w++) {
        for (; q < f.lost.size() && f.lost[q].first == int64_t(w); q++) say(f.lost[q].second);
        if (w < f.tracks.size())
            for (const std::string& ln : f.tracks[w].lines) say(ln);
    }
}

// the axes the alignments take: the iterative shape's or the mass tensor's; null without
const std::array<std::array<double, 3>, 3>* shape_axes(const Track& t, size_t i, bool iterative) {
    if (iterative) return std::isfinite(t.it_q[i]) ? &t.it_axes[i] : nullptr;
    return t.has_shape[i] ? &t.axes_all[i] : nullptr;
}

// ------------------------------------------------------------------ the surroundings
using Points = std::vector<std::pair<size_t, size_t>>;        // (track, place on its branch or in its tree)

// the snapshots with and without grids: of the density at the halo, and of the additions
struct Environment {
    std::vector<int64_t> sampled, skipped, x_sampled, x_skipped, x_coarsen;
    std::vector<std::string> x_void_files;
};

void sample_density(const Options& o, Run& run, int64_t s, const Points& list, std::vector<Track>& tracks, Environment& env) {
    EnvOptions eo;
    eo.method = o.method;
    eo.prefix = o.prefix;
    eo.averaged = !o.raw;
    std::vector<std::array<double, 3>> pos;
    for (const auto& [w, i] : list) pos.push_back(tracks[w].pos[i]);
    std::vector<double> got;
    const Span span(run.stages, "environment density");
    if (!sample_environment(snapdir_path(run.sim, int(s)), run.root, s, pos, eo, got)) return env.skipped.push_back(s);
    env.sampled.push_back(s);
    for (size_t q = 0; q < list.size(); q++) tracks[list[q].first].env_density[list[q].second] = got[q];
}

// the snapshot's 3D periodic grids; false without
bool grids_of(const Options& o, const Run& run, int64_t s, OutputInput& in) {
    InputOverrides ov;
    ov.estimator = o.method == "auto" ? "" : o.method;
    std::string where = snapdir_path(run.sim, int(s));
    if (!o.prefix.empty()) {
        std::string p = o.prefix;
        while (!p.empty() && p.back() == '.') p.pop_back();
        where = (fs::path(where) / p).generic_string();
    }
    try {
        in = find_output(where, ov);
    } catch (const std::exception&) {
        return false;
    }
    return in.kind == "grids" && in.dim == 3 && in.frame.periodic && in.box_known;
}

// the additions at points of one snapshot
struct Additions {
    std::vector<double> smooth;                    // (points, scales): rho / rho_bar
    TidalFrame tidal;
    std::vector<double> void_x, void_r, void_xi;   // the nearest void: distance in its radius, radius (Mpc), distance in R_delta08
    std::vector<int64_t> void_row;
    std::string void_file;
    int64_t coarsen = 1;
};

Additions additions_at(const Options& o, Run& run, const OutputInput& in, const std::vector<std::array<double, 3>>& pos) {
    CatalogueOptions co;
    co.smooth_mpc = o.void_smooth;
    co.cache_dir = o.void_cache;
    co.footprint = o.void_footprint;
    co.gate = o.void_gate;
    const double box = in.full_box_mpc;
    const size_t m = pos.size(), n_env = o.env_smooth.size();
    const bool tidal = o.tidal();
    Additions a;
    a.smooth.resize(m * n_env);
    // (the blocks of the transforms of the whole grid this was once done with: the grid of a table stays the same)
    const int ks = n_env ? blocks_that_fit(in, co, 16.0) : 1, kt = tidal ? blocks_that_fit(in, co, 24.0) : 1;
    if (!ks) throw std::runtime_error("the smoothing does not fit in " + plan_room_text(co) + ": choose a coarser grid");
    if (!kt) throw std::runtime_error("the tidal tensor does not fit in " + plan_room_text(co) + ": choose a coarser grid");
    a.coarsen = std::max(ks, kt);
    if (n_env || tidal) {
        const Span span(run.stages, "additions: smoothed density and tidal tensor");
        const bool both = n_env && tidal && ks == kt;
        DensityEnvironment de;
        if (n_env) de = density_environment(in, ks, box, o.env_smooth, both ? o.tidal_smooth : 0.0, pos);
        if (tidal && !both) de.tidal = density_environment(in, kt, box, {}, o.tidal_smooth, pos).tidal;
        for (size_t r = 0; r < n_env; r++)
            for (size_t q = 0; q < m; q++) a.smooth[q * n_env + r] = de.smooth[r][q];
        a.tidal = std::move(de.tidal);
    }
    if (o.voids) {
        const Span span(run.stages, "additions: voids");
        const CatalogueResult cr = catalogue_for(in, co, "lamina halos", say);
        const VoidSpheres vs = void_spheres(cr.cat, box, o.void_sample, o.void_radius, o.void_definition, false, 1.0);
        std::vector<int64_t> idx;
        nearest_voids(vs, pos, box, idx, a.void_x);
        // inside a void: within its underdense interior (R_v where the mean density inside reaches 0.2 of the cosmic
        // mean); the crossing radius takes in the walls, and its spheres fill the box
        std::vector<int64_t> idx_i;
        nearest_voids(void_spheres(cr.cat, box, o.void_sample, "r_v", "delta08", false, 1.0), pos, box, idx_i, a.void_xi);
        a.void_row.assign(m, -1);
        a.void_r.assign(m, std::nan(""));
        for (size_t q = 0; q < m; q++)
            if (idx[q] >= 0) {
                a.void_row[q] = int64_t(vs.rows[size_t(idx[q])]);
                a.void_r[q] = vs.r[size_t(idx[q])];
            }
        a.void_file = cr.file;
    }
    return a;
}

// ... to the branch points (the first of them) and the merger trees' nodes
void put_additions(const Options& o, const Additions& a, const Points& list, const Points& nodes, std::vector<Track>& tracks) {
    const size_t n_env = o.env_smooth.size(), mb = list.size(), m = mb + nodes.size();
    const bool tidal = o.tidal();
    for (size_t q = mb; q < m; q++) {               // the tree nodes
        Track& t = tracks[nodes[q - mb].first];
        const size_t i = nodes[q - mb].second;
        for (size_t r = 0; r < n_env; r++) t.tr_env[i * n_env + r] = a.smooth[q * n_env + r];
        if (tidal) t.tr_web[i] = int8_t(web_class(&a.tidal.ev[q * 3], o.lambda_th));
        if (o.voids) t.tr_void_x[i] = a.void_x[q];
    }
    for (size_t q = 0; q < mb; q++) {
        Track& t = tracks[list[q].first];
        const size_t i = list[q].second;
        for (size_t r = 0; r < n_env; r++) t.env_smooth[i * n_env + r] = a.smooth[q * n_env + r];
        if (tidal) {
            for (int k = 0; k < 3; k++) t.tidal_ev[i * 3 + size_t(k)] = a.tidal.ev[q * 3 + size_t(k)];
            for (int k = 0; k < 9; k++) t.tidal_vec[i * 9 + size_t(k)] = a.tidal.evec[q * 9 + size_t(k)];
            t.web[i] = int8_t(web_class(&a.tidal.ev[q * 3], o.lambda_th));
        }
        if (o.voids) {
            t.void_x[i] = a.void_x[q];
            t.void_xi[i] = a.void_xi[q];
            t.void_r[i] = a.void_r[q];
            t.void_row[i] = a.void_row[q];
        }
    }
}

// the spin and the shape's major and minor axes against the tidal axes
void against_tidal_axes(bool iterative, Track& t) {
    for (size_t i = 0; i < t.snap.size(); i++) {
        if (!std::isfinite(t.tidal_ev[i * 3])) continue;
        const auto* ax = shape_axes(t, i, iterative);
        for (size_t k = 0; k < 3; k++) {
            const double* e = &t.tidal_vec[(i * 3 + k) * 3];
            t.spin_tidal[i * 3 + k] = abs_cos(t.spin[i].data(), e);
            if (ax) {
                t.major_tidal[i * 3 + k] = abs_cos((*ax)[0].data(), e);
                t.minor_tidal[i * 3 + k] = abs_cos((*ax)[2].data(), e);
            }
        }
    }
}

// a snapshot's grid is read for the density and for the additions one right after the other (from the disk once)
Environment measure_environment(const Options& o, Run& run, std::vector<Track>& tracks) {
    Environment env;
    if (!o.no_env)
        for (Track& t : tracks) t.env_density.assign(t.snap.size(), std::nan(""));
    // per snapshot: the branch points, then the merger trees' nodes
    std::map<int64_t, std::pair<Points, Points>, std::greater<int64_t>> at_snap;
    for (size_t w = 0; w < tracks.size(); w++) {
        for (size_t i = 0; i < tracks[w].snap.size(); i++) at_snap[tracks[w].snap[i]].first.push_back({w, i});
        if (!o.additions()) continue;
        for (size_t i = 0; i < tracks[w].tr_snap.size(); i++) at_snap[tracks[w].tr_snap[i]].second.push_back({w, i});
    }
    for (const auto& [s, both] : at_snap) {
        const Points& list = both.first;
        const Points& nodes = both.second;
        if (!o.no_env && !list.empty()) sample_density(o, run, s, list, tracks, env);
        if (!o.additions()) continue;
        OutputInput in;
        if (!grids_of(o, run, s, in)) {
            env.x_skipped.push_back(s);
            continue;
        }
        std::vector<std::array<double, 3>> pos;
        auto put_pos = [&](const std::array<double, 3>& x) {
            std::array<double, 3> p;
            for (int a = 0; a < 3; a++) {
                double f = std::fmod(x[size_t(a)] / run.box_h, 1.0);
                if (f < 0) f += 1.0;
                p[size_t(a)] = f * in.full_box_mpc;
            }
            pos.push_back(p);
        };
        for (const auto& [w, i] : list) put_pos(tracks[w].pos[i]);
        for (const auto& [w, i] : nodes) put_pos(tracks[w].tr_pos[i]);
        try {
            const Additions a = additions_at(o, run, in, pos);
            env.x_sampled.push_back(s);
            env.x_coarsen.push_back(a.coarsen);
            env.x_void_files.push_back(a.void_file);
            put_additions(o, a, list, nodes, tracks);
        } catch (const std::exception& e) {
            say("  snapshot " + std::to_string(s) + ": " + e.what() + " -> no environment additions there");
            env.x_skipped.push_back(s);
        }
    }
    if (o.tidal())
        for (Track& t : tracks) against_tidal_axes(o.shape_iter, t);
    return env;
}

void say_environment(const Options& o, const Environment& env) {
    if (!o.no_env) {
        if (!env.sampled.empty())
            say("  environment sampled at " + std::to_string(env.sampled.size()) + " snapshots (" +
                std::to_string(env.sampled.back()) + ".." + std::to_string(env.sampled.front()) + ")");
        if (!env.skipped.empty())
            say("  no field grids at " + std::to_string(env.skipped.size()) +
                " snapshots -> environment NaN there (e.g. " + pylist(env.skipped, 6) + "...)");
        if (env.sampled.empty())
            say("lamina halos: WARNING: no field grids at any of the halos' snapshots: every environment column is NaN "
                "(the snapshot folders hold no ps_output.* / output.* or sized ps_output1024.* set; --prefix names one)");
    }
    if (o.additions()) {
        if (!env.x_sampled.empty())
            say("  environment additions at " + std::to_string(env.x_sampled.size()) + " snapshots (" +
                std::to_string(env.x_sampled.back()) + ".." + std::to_string(env.x_sampled.front()) + ")");
        if (!env.x_skipped.empty())
            say("  no grid set at " + std::to_string(env.x_skipped.size()) + " snapshots -> environment additions NaN there");
    }
}

// the directions in the frame: the shape's major and minor axes (as the alignments take them), the spin, the tidal
// e_1 and e_3; an axis has no sign, so each keeps the side of the later snapshot's
void turn_into_frame(bool iterative, bool tidal, Track& t) {
    const size_t n = t.snap.size();
    double prev[5][3] = {};
    bool have[5] = {};
    for (size_t i = 0; i < n; i++) {
        const double* v[5] = {nullptr, nullptr, t.spin[i].data(), nullptr, nullptr};
        if (const auto* ax = shape_axes(t, i, iterative)) {
            v[0] = (*ax)[0].data();
            v[1] = (*ax)[2].data();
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

// ------------------------------------------------------------------ the table
void put_typed(TableWriter& tw, const std::string& name, const std::vector<double>& v, bool f32) {
    if (!f32) return tw.f64(name, v);
    std::vector<float> w(v.begin(), v.end());
    tw.f32(name, w);
}

// rows of three (or of three times three) one after another
template <class Rows>
std::vector<double> flat(const Rows& rows) {
    std::vector<double> out;
    for (const auto& r : rows) out.insert(out.end(), r.begin(), r.end());
    return out;
}
std::vector<double> flat(const std::vector<std::array<std::array<double, 3>, 3>>& axes) {
    std::vector<double> out;
    for (const auto& a3 : axes)
        for (const auto& v : a3) out.insert(out.end(), v.begin(), v.end());
    return out;
}

std::vector<double> in_ckpc(std::vector<double> ckpc_h, double hubble) {
    for (double& x : ckpc_h) x /= hubble;
    return ckpc_h;
}

void write_branch(TableWriter& tw, const std::string& pre, bool environment, const Track& t) {
    const hsize_t n = hsize_t(t.snap.size());
    tw.attr(pre + "subfind0", t.subfind0);
    tw.i64(pre + "snap", t.snap);
    tw.f64(pre + "redshift", t.redshift);
    tw.i64(pre + "subfind_id", t.subfind_id);
    tw.u8(pre + "central", t.central);
    put_typed(tw, pre + "mass_msun", t.mass, t.mass32);
    put_typed(tw, pre + "r_half_ckpc", t.r_half, t.r_half32);
    put_typed(tw, pre + "r200c_ckpc", t.r200c, t.r200c32);
    tw.f64(pre + "b_over_a", t.b_over_a);
    tw.f64(pre + "c_over_a", t.c_over_a);
    tw.f64(pre + "triaxiality", t.triax);
    tw.f64(pre + "major_axis_cos", t.major_cos);
    tw.f64(pre + "spin_cos", t.spin_cos);
    tw.f64(pre + "pos_ckpc_h", flat(t.pos), {n, 3});
    tw.u8(pre + "shape_missing", t.shape_missing);
    tw.i64(pre + "merger_snap", t.m_snap);
    tw.f64(pre + "merger_redshift", t.m_redshift);
    tw.f64(pre + "merger_ratio", t.m_ratio);
    tw.f64(pre + "merger_sec_mass", t.m_sec_mass);
    tw.f64(pre + "merger_main_mass", t.m_main_mass);
    tw.i64(pre + "merger_sec_subfind", t.m_sec_subfind);
    if (environment) tw.f64(pre + "env_density", t.env_density);
}

void write_surroundings(TableWriter& tw, const std::string& pre, const Options& o, const Track& t) {
    const hsize_t n = hsize_t(t.snap.size()), n_env = hsize_t(o.env_smooth.size());
    if (n_env) tw.f64(pre + "env_smooth", t.env_smooth, {n, n_env});
    if (o.tidal()) {
        tw.f64(pre + "tidal_eigenvalues", t.tidal_ev, {n, 3});
        tw.f64(pre + "tidal_axes", t.tidal_vec, {n, 3, 3});
        tw.i8(pre + "web_class", t.web);
        tw.f64(pre + "spin_tidal_cos", t.spin_tidal, {n, 3});
        tw.f64(pre + "major_tidal_cos", t.major_tidal, {n, 3});
        tw.f64(pre + "minor_tidal_cos", t.minor_tidal, {n, 3});
    }
    if (o.voids) {
        tw.f64(pre + "void_x", t.void_x);
        tw.f64(pre + "void_r_mpc", t.void_r);
        tw.i64(pre + "void_row", t.void_row);
        tw.f64(pre + "void_x_interior", t.void_xi);
        std::vector<uint8_t> inside(t.void_xi.size());
        for (size_t i = 0; i < inside.size(); i++) inside[i] = t.void_xi[i] < 1.0;
        tw.u8(pre + "in_void", inside);
    }
}

void write_shapes(TableWriter& tw, const std::string& pre, const Options& o, double hubble, const Track& t) {
    const hsize_t n = hsize_t(t.snap.size());
    if (o.shape_iter) {
        tw.f64(pre + "it_b_over_a", t.it_q);
        tw.f64(pre + "it_c_over_a", t.it_s);
        tw.f64(pre + "it_triaxiality", t.it_triax);
        tw.f64(pre + "it_axes", flat(t.it_axes), {n, 3, 3});
        tw.f64(pre + "it_major_ckpc", in_ckpc(t.it_major, hubble));
        tw.f64(pre + "it_r0_ckpc", in_ckpc(t.it_r0, hubble));
        tw.i64(pre + "it_n_used", t.it_n);
        tw.i64(pre + "it_iterations", t.it_iter);
        tw.u8(pre + "it_converged", t.it_conv);
    }
    if (o.additions() || o.shape_iter) {           // the mass tensor's axes, for the figures
        tw.f64(pre + "shape_axes", flat(t.axes_all), {n, 3, 3});
        tw.f64(pre + "spin", flat(t.spin), {n, 3});
    }
}

// the evolution in the fixed frame: the directions, the shape against radius, the images
void write_evolution(TableWriter& tw, const std::string& pre, const Options& o, double hubble, const Track& t) {
    const hsize_t n = hsize_t(t.snap.size()), R = hsize_t(o.shape_radii.size()), P = hsize_t(o.images);
    if (!R && !P) return;
    tw.f64(pre + "frame", flat(t.frame), {3, 3});
    tw.attr(pre + "frame_snap", t.frame_snap);
    tw.attr(pre + "frame_source", t.frame_snap >= 0 ? t.frame_source : std::string("box"));
    tw.f64(pre + "frame_dirs", t.dirs, {n, 5, 3});
    if (R) {
        tw.f64(pre + "sr_b_over_a", t.sr_q, {n, R});
        tw.f64(pre + "sr_c_over_a", t.sr_s, {n, R});
        tw.f64(pre + "sr_major_ckpc", in_ckpc(t.sr_major, hubble), {n, R});
        tw.f64(pre + "sr_axes", t.sr_axes, {n, R, 3, 3});
        // each radius's major axis against the largest radius's (the twist of the halo from inside out)
        const size_t out_r = size_t(std::max_element(o.shape_radii.begin(), o.shape_radii.end()) - o.shape_radii.begin());
        std::vector<double> twist(size_t(n) * R, std::nan(""));
        for (size_t i = 0; i < size_t(n); i++)
            for (size_t r = 0; r < R; r++)
                if (std::isfinite(t.sr_q[i * R + r]) && std::isfinite(t.sr_q[i * R + out_r]))
                    twist[i * R + r] = abs_cos(&t.sr_axes[(i * R + r) * 9], &t.sr_axes[(i * R + out_r) * 9]);
        tw.f64(pre + "sr_major_cos", twist, {n, R});
        tw.i64(pre + "sr_n_used", t.sr_n, {n, R});
        tw.u8(pre + "sr_converged", t.sr_conv, {n, R});
        tw.f64(pre + "r_conv_ckpc", in_ckpc(t.r_conv, hubble));
    }
    if (P) {
        tw.f32(pre + "image", t.img, {n, 3, P, P});
        tw.i64(pre + "image_n", t.img_n);
        tw.f64(pre + "image_half_ckpc_h", t.img_half);
        if (R) tw.f64(pre + "sr_shadow_ckpc_h", t.sr_ell, {n, R, 3, 3});
        if (o.shape_iter) tw.f64(pre + "it_shadow_ckpc_h", t.it_ell, {n, 3, 3});
    }
}

void write_tree(TableWriter& tw, const std::string& pre, const Options& o, const theory::Cosmo& cosmo, const Track& t) {
    const hsize_t T = hsize_t(t.tr_snap.size());
    tw.i64(pre + "tree_snap", t.tr_snap);
    tw.f64(pre + "tree_redshift", t.tr_redshift);
    std::vector<double> tt(t.tr_redshift.size(), std::nan(""));   // cosmic time: the diagram's axis
    std::map<int64_t, double> at;                                 // once a snapshot
    for (size_t q = 0; q < tt.size(); q++) {
        if (!std::isfinite(t.tr_redshift[q])) continue;
        const auto [it, fresh] = at.emplace(t.tr_snap[q], 0.0);
        if (fresh) it->second = cosmic_time_gyr(1.0 / (1.0 + t.tr_redshift[q]), cosmo);
        tt[q] = it->second;
    }
    tw.f64(pre + "tree_time_gyr", tt);
    tw.i64(pre + "tree_desc", t.tr_desc);
    tw.i64(pre + "tree_subfind", t.tr_subfind);
    tw.f64(pre + "tree_row", t.tr_y);
    put_typed(tw, pre + "tree_mass_msun", t.tr_mass, t.mass32);
    tw.u8(pre + "tree_main", t.tr_main);
    tw.f64(pre + "tree_pos_ckpc_h", flat(t.tr_pos), {T, 3});
    if (!o.env_smooth.empty()) tw.f64(pre + "tree_env_smooth", t.tr_env, {T, hsize_t(o.env_smooth.size())});
    if (o.tidal()) tw.i8(pre + "tree_web_class", t.tr_web);
    if (o.voids) tw.f64(pre + "tree_void_x", t.tr_void_x);
}

void write_head(TableWriter& tw, const Options& o, const Run& run, const Followed& f, const Environment& env) {
    tw.attr("format", kFormat);
    tw.attr("sim", run.sim);
    tw.attr("start_snap", o.start_snap);
    tw.attr("tree_dir", run.tree_dir);
    tw.attr("n_chunks", int64_t(run.trees->paths().size()));
    tw.attr("hubble", run.hubble);
    tw.attr("box_ckpc_h", run.box_h);
    tw.attr("min_ratio", o.min_ratio);
    tw.attr("max_particles", o.max_particles);
    tw.attr("environment", !o.no_env);
    tw.attr("method", o.method);
    tw.attr("prefix", o.prefix);
    tw.attr("raw", o.raw);
    tw.attr("n_halos", int64_t(f.tracks.size()));
    tw.i64("asked", run.subhalos);
    tw.i64("not_tracked", f.not_found);
    tw.i64("env_sampled_snaps", env.sampled);
    tw.i64("env_skipped_snaps", env.skipped);
}

// the additions' snapshots and settings
void write_additions(TableWriter& tw, const Options& o, const Environment& env, const std::string& tree_cosmology) {
    if (o.additions()) {
        tw.i64("extras_sampled_snaps", env.x_sampled);
        tw.i64("extras_skipped_snaps", env.x_skipped);
        tw.i64("extras_coarsen", env.x_coarsen);
        if (o.voids) tw.strings("void_catalogues", env.x_void_files);
    }
    if (!o.env_smooth.empty()) tw.f64("env_smooth_mpc", o.env_smooth);
    tw.attr("tidal_smooth_mpc", o.tidal_smooth);
    tw.attr("lambda_th", o.lambda_th);
    tw.attr("voids", o.voids);
    if (o.voids) {
        tw.attr("void_smooth_mpc", o.void_smooth);
        tw.attr("void_sample", o.void_sample);
        tw.attr("void_radius", o.void_radius);
        tw.attr("void_definition", o.void_definition);
        tw.attr("void_gate", o.void_gate);
        tw.attr("void_footprint", int64_t(o.void_footprint));
    }
    tw.attr("shape_iterative", o.shape_iter);
    const bool nr = !o.shape_radii.empty();
    if (o.shape_iter || nr) {
        tw.attr("shape_keep", o.shape_keep);
        tw.attr("shape_weight", o.shape_weight);
        tw.attr("shape_min_particles", o.shape_min_particles);
        tw.attr("shape_tol", o.shape_tol);
        tw.attr("shape_max_iter", int64_t(o.shape_max_iter));
    }
    if (nr) {
        tw.attr("shape_region", o.shape_region);
        tw.attr("shape_shell_dex", o.shape_shell_dex);
    }
    if (o.tidal()) tw.attr("alignment_shape", o.shape_iter ? "iterative" : "mass tensor");
    if (nr) tw.f64("shape_radii", o.shape_radii);
    tw.attr("images", int64_t(o.images));
    if (o.images) {
        tw.attr("image_extent", o.image_extent);
        tw.attr("image_scale", o.image_scale);
        tw.strings("image_planes", {"major-intermediate", "major-minor", "intermediate-minor"});
    }
    tw.attr("tree", o.tree);
    if (o.tree) {
        tw.attr("tree_cosmology", tree_cosmology);
        tw.attr("tree_min_ratio", o.tree_min_ratio);
        tw.attr("tree_max_nodes", o.tree_max_nodes);
    }
}

void write_table(const Options& o, Run& run, const Followed& f, const Environment& env) {
    const Span span(run.stages, "table");
    std::string cosmo_source;                      // the cosmology of the trees' cosmic times
    theory::Cosmo cosmo;
    if (o.tree) cosmo = theory::snapshot_cosmology(snapdir_path(run.sim, int(o.start_snap)), &cosmo_source);
    TableWriter tw(o.out);
    write_head(tw, o, run, f, env);
    for (size_t w = 0; w < f.tracks.size(); w++) {
        const std::string pre = "halo" + std::to_string(w) + "_";
        const Track& t = f.tracks[w];
        write_branch(tw, pre, !o.no_env, t);
        write_surroundings(tw, pre, o, t);
        write_shapes(tw, pre, o, run.hubble, t);
        write_evolution(tw, pre, o, run.hubble, t);
        if (o.tree) write_tree(tw, pre, o, cosmo, t);
    }
    write_additions(tw, o, env, cosmo_source);
    tw.close();
}

void measure_and_write(const Options& o) {
    Run run;
    open_run(o, run);
    Followed f = follow_all(o, run);
    measure_shapes(o, run, f.tracks);
    for (Track& t : f.tracks) compare_with_latest(o.min_ratio, t);
    say_lines(f);
    Environment env;
    if (!f.tracks.empty()) {
        env = measure_environment(o, run, f.tracks);
        say_environment(o, env);
    }
    if (o.images || !o.shape_radii.empty())
        for (Track& t : f.tracks) turn_into_frame(o.shape_iter, o.tidal(), t);
    write_table(o, run, f, env);
    say("lamina halos: " + std::to_string(f.tracks.size()) + " subhalo(s) tracked -> " + o.out);
}

}  // namespace

int run_halos(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::variables_map vm;
    if (!cli_parse("halos", argc, argv, opts, po::positional_options_description(), vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = problem_of(o); !why.empty()) {
        say("lamina halos: " + why);
        return 2;
    }
    if (o.threads > 0) omp_set_num_threads(o.threads);
    fftw_threads(omp_get_max_threads());          // the catalogues it builds: their transforms threaded, as lamina voids
    if (!o.data_root.empty()) ::setenv("LAMINA_DATA_ROOT", o.data_root.c_str(), 1);
    h5::quiet();
    try {
        measure_and_write(o);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina halos: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
