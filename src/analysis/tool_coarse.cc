// lamina coarse: the coarse copies of a 3D output's grids, for the launcher's Explore (it shows a z-plane from a small
// copy at once while the full plane is read, and its 3D view averages a copy instead of the whole grid).
//
// For each level L (default 512 256) below the grid's N that divides it, every grid file '<prefix>.<suffix>' gets a
// copy '<dir>/coarse<L>/<prefix>.<suffix>' at L^3, then the level's record in the output's '<prefix>.manifest.json'
// (section "coarse"), which vouches for each copy while its full grid is unchanged (io.coarse_files). A copy is, over each block of (N/L)^3 cells:
//   mean  the mean (the cell averages a run writes: density, velocity, the face gradient: exact at L^3)
//   or    a bitwise OR (the bitmasks and flags)
//   mass  the velocity dispersion over the block's mass: sum_i rho_i (sigma_i^2 + (v_i - V)(v_i - V)) / sum_i rho_i,
//         V the block's density-weighted velocity (the trace and the tensor; 'mass-den' without a velocity grid)
//   mass-vel  the velocity: the block's momentum over its mass, sum_i rho_i v_i / sum_i rho_i (the mean where it holds
//         no mass); a copy weighted by other grids names them in its stamp record ('deps') and goes stale with them
// One pass over each file makes every level. The full grids are only read.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

#include "cli.h"
#include "../posix_compat.h"
#include <cerrno>
#include <fcntl.h>

#include "fieldset.h"
#include "tools.h"
#include "util.h"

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

// Reads x-layers [s, s+k) of a grid file of n^2 x ncomp values per layer, in file order: read() the raw bytes (the
// read-ahead thread's part), then values() as double (on all cores)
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
    // the next k layers' bytes (the file is read in order), in 4 parts side by side (a fast disk's speed)
    void read(int64_t k, std::vector<unsigned char>& raw) {
        const int64_t count = k * n * n * ncomp * item;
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
    void values(const std::vector<unsigned char>& raw, std::vector<double>& out) const {
        const int64_t count = int64_t(raw.size()) / item;
        out.resize(size_t(count));
        if (item == 4) {
            const float* v = reinterpret_cast<const float*>(raw.data());
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < count; i++) out[size_t(i)] = double(v[i]);
        } else {
            std::memcpy(out.data(), raw.data(), raw.size());
        }
    }
};

void write_values(FILE* f, const std::vector<double>& y, int item, const std::string& path) {
    if (item == 4) {
        std::vector<float> o(y.size());
        for (size_t i = 0; i < y.size(); i++) o[i] = float(y[i]);
        if (std::fwrite(o.data(), 4, o.size(), f) != o.size()) throw std::runtime_error("cannot write " + path);
    } else {
        if (std::fwrite(y.data(), 8, y.size(), f) != y.size()) throw std::runtime_error("cannot write " + path);
    }
}

// A level's accumulators over its cells: (k_lv, lv, lv) cells of 'width' numbers each, for 'mode'.
struct Level {
    int lv;
    FILE* out;
    std::string path;
};

// One pass over the full grid 'src' writing each level's copy. The finest level from the full grid, each coarser one
// from the level before it: sums of sums, ORs of ORs, class counts of counts, (mass, mean, scatter) combined.
// The next slab is read while this one is summed (a thread), and a slab's output x-layers are summed side by side:
// each output cell's sums still add its input cells in file order (layer, row, column), so the copies are the same
// bytes as one thread's.
void coarsen_file(const std::string& root, const std::string& sfx, const std::string& src, std::vector<Level>& levels,
                  int64_t n, int item, int64_t ncomp, const std::string& mode) {
    std::sort(levels.begin(), levels.end(), [](const Level& a, const Level& b) { return a.lv > b.lv; });  // finest first
    const int64_t fmax = n / levels.back().lv;
    const bool mass = mode == "mass" || mode == "mass-den" || mode == "mass-vel";
    // a slab: kSlabBytes of this file and the density and velocity read beside it (two slabs read at a time)
    const int64_t layer = n * n * (ncomp + (mass ? 1 : 0) + (mode == "mass" ? 3 : 0)) * item;
    int64_t step = std::max<int64_t>(fmax, (kSlabBytes / layer) / fmax * fmax);
    LayerFile main(src, n, ncomp, item);
    const std::string pass = starts_with(sfx, "a_") ? "a_" : "";
    std::unique_ptr<LayerFile> den, vel;
    if (mass) {
        den = std::make_unique<LayerFile>(root + "." + pass + "den", n, 1, item);
        if (mode == "mass") vel = std::make_unique<LayerFile>(root + "." + pass + "vel", n, 3, item);
    }
    const bool tensor = ncomp == 6;
    const int64_t T = tensor ? 6 : 1;                         // scatter components
    // the (i, j) of each tensor component: xx xy xz yy yz zz
    const int ti[6] = {0, 0, 0, 1, 1, 2}, tj[6] = {0, 1, 2, 1, 2, 2};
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
    std::vector<double> a, d, v;
    std::vector<std::vector<double>> acc(levels.size());      // each level's accumulators (kept: no page faults anew)
    for (int64_t s = 0; s < n; s += step) {
        const int64_t k = std::min(step, n - s);
        std::future<void> next;
        if (s + step < n) next = std::async(std::launch::async, [&, s] { read_slab(s + step, ahead); });
        try {
            main.values(cur.a, a);
            if (den) den->values(cur.d, d);
            if (vel) vel->values(cur.v, v);
        } catch (...) {
            if (next.valid()) next.wait();
            throw;
        }
        int64_t side = n, kk = k;               // the current resolution: kk x side x side cells
        const std::vector<double>* xp = nullptr;   // the finer level's accumulators (null: the full grid's values)
        int64_t width = 0;                      // numbers per current cell
        bool fine = true;
        for (size_t li = 0; li < levels.size(); li++) {
            Level& L = levels[li];
            const int64_t g = side / L.lv, mk = kk / g, ml = L.lv;
            std::vector<double>& y = acc[li];   // this level's accumulators
            const std::vector<double>& x = fine ? a : *xp;
            if (mode == "mean") {
                width = ncomp;
                y.assign(size_t(mk * ml * ml * ncomp), 0.0);
#pragma omp parallel for schedule(dynamic, 1)
                for (int64_t pp = 0; pp < mk; pp++)
                    for (int64_t p = pp * g; p < (pp + 1) * g; p++)
                        for (int64_t r = 0; r < side; r++)
                            for (int64_t c = 0; c < side; c++) {
                                const size_t si = size_t(((p * side + r) * side + c) * ncomp);
                                const size_t di = size_t((((p / g) * ml + r / g) * ml + c / g) * ncomp);
                                for (int64_t q = 0; q < ncomp; q++) y[di + size_t(q)] += x[si + size_t(q)];
                            }
                const double div = double((n / ml) * (n / ml) * (n / ml));
                std::vector<double> o(y.size());
#pragma omp parallel for schedule(static)
                for (size_t i = 0; i < y.size(); i++) o[i] = y[i] / div;
                write_values(L.out, o, item, L.path);
            } else if (mode == "or") {
                width = ncomp;
                std::vector<int64_t> yi(size_t(mk * ml * ml * ncomp), 0);
#pragma omp parallel for schedule(dynamic, 1)
                for (int64_t pp = 0; pp < mk; pp++)
                    for (int64_t p = pp * g; p < (pp + 1) * g; p++)
                        for (int64_t r = 0; r < side; r++)
                            for (int64_t c = 0; c < side; c++) {
                                const size_t si = size_t(((p * side + r) * side + c) * ncomp);
                                const size_t di = size_t((((p / g) * ml + r / g) * ml + c / g) * ncomp);
                                for (int64_t q = 0; q < ncomp; q++) {
                                    const double val = x[si + size_t(q)];
                                    // numpy's astype(int64): toward zero (a NaN as the minimum int64, as on arm64/x86)
                                    const int64_t iv = std::isfinite(val) ? int64_t(val) : INT64_MIN;
                                    yi[di + size_t(q)] |= iv;
                                }
                            }
                y.resize(yi.size());
                for (size_t i = 0; i < yi.size(); i++) y[i] = double(yi[i]);
                write_values(L.out, y, item, L.path);
            } else if (mode == "mass-vel") {    // per cell M, sum rho v (3), the plain sums (3)
                width = 1 + 2 * ncomp;
                const int64_t cells = mk * ml * ml;
                y.assign(size_t(cells * width), 0.0);
                const int64_t fw = fine ? 0 : width;
#pragma omp parallel for schedule(dynamic, 1)
                for (int64_t pp = 0; pp < mk; pp++)
                    for (int64_t p = pp * g; p < (pp + 1) * g; p++)
                        for (int64_t r = 0; r < side; r++)
                            for (int64_t c = 0; c < side; c++) {
                                const int64_t ci = (p * side + r) * side + c;
                                const int64_t di = ((p / g) * ml + r / g) * ml + c / g;
                                double* Y = &y[size_t(di * width)];
                                if (fine) {
                                    const double r0 = d[size_t(ci)];
                                    const double rho = std::isfinite(r0) && r0 > 0 ? r0 : 0.0;   // no negative mass
                                    Y[0] += rho;
                                    for (int64_t q = 0; q < ncomp; q++) {
                                        Y[1 + q] += rho * a[size_t(ci * ncomp + q)];
                                        Y[1 + ncomp + q] += a[size_t(ci * ncomp + q)];
                                    }
                                } else {
                                    const double* X = &x[size_t(ci * fw)];
                                    for (int64_t q = 0; q < width; q++) Y[q] += X[q];
                                }
                            }
                std::vector<double> o(size_t(cells * ncomp));
                const double blk = double((n / ml) * (n / ml) * (n / ml));
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < cells; i++) {
                    const double* Y = &y[size_t(i * width)];
                    for (int64_t q = 0; q < ncomp; q++)
                        o[size_t(i * ncomp + q)] = Y[0] > 0 ? Y[1 + q] / Y[0] : Y[1 + ncomp + q] / blk;
                }
                write_values(L.out, o, item, L.path);
            } else {                            // mass: per cell M, V[3], W[T] (scatter about V, sigma^2 included),
                                                // then the plain sums of sigma^2 (for a block that holds no mass)
                width = 1 + 3 + T + ncomp;
                const int64_t P0 = 4 + T;
                const int64_t cells = mk * ml * ml;
                y.assign(size_t(cells * width), 0.0);
                const int64_t fw = fine ? 0 : width;
                // pass 1: M, the plain sums and the density-weighted velocity of each block
#pragma omp parallel for schedule(dynamic, 1)
                for (int64_t pp = 0; pp < mk; pp++)
                    for (int64_t p = pp * g; p < (pp + 1) * g; p++)
                        for (int64_t r = 0; r < side; r++)
                            for (int64_t c = 0; c < side; c++) {
                                const int64_t ci = (p * side + r) * side + c;
                                const int64_t di = ((p / g) * ml + r / g) * ml + c / g;
                                double* Y = &y[size_t(di * width)];
                                if (fine) {
                                    const double rho = d[size_t(ci)];
                                    Y[0] += rho;
                                    if (vel)
                                        for (int q = 0; q < 3; q++) Y[1 + q] += rho * v[size_t(ci * 3 + q)];
                                    for (int64_t q = 0; q < ncomp; q++) Y[P0 + q] += a[size_t(ci * ncomp + q)];
                                } else {
                                    const double* X = &x[size_t(ci * fw)];
                                    Y[0] += X[0];
                                    for (int q = 0; q < 3; q++) Y[1 + q] += X[0] * X[1 + q];
                                    for (int64_t q = 0; q < ncomp; q++) Y[P0 + q] += X[P0 + q];
                                }
                            }
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < cells; i++) {
                    double* Y = &y[size_t(i * width)];
                    for (int q = 0; q < 3; q++) Y[1 + q] = Y[0] > 0 ? Y[1 + q] / Y[0] : 0.0;
                }
                // pass 2: the scatter about it, the cells' own dispersion (or the finer blocks' scatter) included
#pragma omp parallel for schedule(dynamic, 1)
                for (int64_t pp = 0; pp < mk; pp++)
                    for (int64_t p = pp * g; p < (pp + 1) * g; p++)
                        for (int64_t r = 0; r < side; r++)
                            for (int64_t c = 0; c < side; c++) {
                                const int64_t ci = (p * side + r) * side + c;
                                const int64_t di = ((p / g) * ml + r / g) * ml + c / g;
                                double* Y = &y[size_t(di * width)];
                                double dv[3] = {0, 0, 0}, w, own[6];
                                if (fine) {
                                    w = d[size_t(ci)];
                                    if (vel)
                                        for (int q = 0; q < 3; q++) dv[q] = v[size_t(ci * 3 + q)] - Y[1 + q];
                                    for (int64_t t = 0; t < T; t++) own[t] = w * a[size_t(ci * ncomp + t)];
                                } else {
                                    const double* X = &x[size_t(ci * fw)];
                                    w = X[0];
                                    for (int q = 0; q < 3; q++) dv[q] = X[1 + q] - Y[1 + q];
                                    for (int64_t t = 0; t < T; t++) own[t] = X[4 + t];
                                }
                                for (int64_t t = 0; t < T; t++) {
                                    const double spread = tensor ? dv[ti[t]] * dv[tj[t]] : dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
                                    Y[4 + t] += own[t] + w * spread;
                                }
                            }
                std::vector<double> o(size_t(cells * ncomp));
                const double blk = double((n / ml) * (n / ml) * (n / ml));
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < cells; i++) {
                    const double* Y = &y[size_t(i * width)];
                    for (int64_t t = 0; t < ncomp; t++) {
                        double val;
                        if (Y[0] > 0) {
                            val = Y[4 + t] / Y[0];
                            if (!tensor || ti[t] == tj[t]) val = std::max(val, 0.0);
                        } else {
                            val = Y[P0 + t] / blk;
                        }
                        o[size_t(i * ncomp + t)] = val;
                    }
                }
                write_values(L.out, o, item, L.path);
            }
            xp = &y;
            side = ml;
            kk = mk;
            fine = false;
        }
        (void)width;
        if (next.valid()) next.get();           // (a read error is this slab's)
        std::swap(cur, ahead);
    }
}

std::string levels_text(const std::vector<int>& lv) {
    std::string s;
    for (size_t i = 0; i < lv.size(); i++) s += (i ? ", " : "") + std::to_string(lv[i]) + "^3";
    return s;
}

std::string write_output(const std::string& root_in, const std::vector<int>& levels_in, bool force) {
    std::string root = root_in;
    while (root.size() > 1 && root.back() == '/') root.pop_back();
    const Shape sh = density_shape(root);
    if (!sh.n) return root + ": no 3D density grid: nothing to do";
    const int64_t n = sh.n;
    std::vector<int> levels;
    for (int lv : levels_in)
        if (lv > 0 && lv < n && n % lv == 0) levels.push_back(lv);
    if (levels.empty()) return root + ": a " + std::to_string(n) + "^3 grid: no coarser level of --levels divides it";
    std::map<std::string, std::string> grids;   // sfx -> path (sorted)
    for (const auto& sfx : coarse_grid_suffixes()) {
        const std::string p = root + "." + sfx;
        bool bad = false;
        for (const char* e : kNoGrid) bad = bad || ends_with(p, e);
        if (bad || !fs::is_regular_file(p)) continue;
        const int64_t size = file_stamp(p).size;
        if (size > 0 && size % (n * n * n * sh.item) == 0) grids[sfx] = p;
    }
    // per level, the copies to write: those its stamp does not vouch for under today's rules (all with --force)
    std::map<int, std::vector<std::string>> todo;
    std::map<int, json::object> keep;           // the records of the copies that stay
    for (int lv : levels) {
        const auto have = coarse_files(root, lv);
        const std::optional<json::object> stamp = coarse_record(root, lv);
        for (const auto& [sfx, p] : grids) {
            const bool vouched = !force && have.count(sfx) && stamp &&
                                 stamp->at("files").as_object().contains(sfx) &&
                                 json_str(stamp->at("files").as_object().at(sfx).as_object().at("mode")) ==
                                     copy_mode(root, sfx);
            if (vouched) keep[lv][sfx] = stamp->at("files").as_object().at(sfx);
            else todo[lv].push_back(sfx);
        }
        if (todo[lv].empty()) todo.erase(lv);
    }
    if (todo.empty()) return root + ": up to date (" + levels_text(levels) + ")";
    double need = 0;
    for (const auto& [lv, sfxs] : todo)
        for (const auto& sfx : sfxs) need += double(file_stamp(grids[sfx]).size) * std::pow(double(lv) / double(n), 3);
    const std::string parent = fs::path(root).parent_path().generic_string();
    if (disk_free_bytes(parent.empty() ? "." : parent) < need + 1e9) {
        char b[64];
        std::snprintf(b, sizeof b, "%.1f", need / 1e9);
        throw std::runtime_error(root + ": " + parent + " needs " + b + " GB free");
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& [lv, sfxs] : todo) {
        fs::create_directories(coarse_dir(root, lv));
        clear_coarse_record(root, lv);                         // nothing old stays trusted while this writes
    }
    std::map<int, json::object> stamps = keep;
    std::set<std::string> all_sfx;
    for (const auto& [lv, sfxs] : todo) all_sfx.insert(sfxs.begin(), sfxs.end());
    int written = 0;
    for (const auto& sfx : all_sfx) {
        const std::string& p = grids[sfx];
        const FileStamp st = file_stamp(p);
        const int64_t ncomp = st.size / (n * n * n * sh.item);
        const std::string mode = copy_mode(root, sfx);
        std::vector<std::pair<std::string, FileStamp>> dep_stamps;     // the mass rule reads these too
        if (mode == "mass" || mode == "mass-den" || mode == "mass-vel") {
            const std::string pass = starts_with(sfx, "a_") ? "a_" : "";
            for (const char* dep : {"den", "vel"})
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
            coarsen_file(root, sfx, p, outs, n, sh.item, ncomp, mode);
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
    for (const auto& [lv, sfxs] : todo) {                 // last: the copies are complete
        json::object s;
        s["prefix"] = fs::path(root).filename().generic_string();
        s["level"] = lv;
        s["n"] = n;
        s["itemsize"] = sh.item;
        json::object files;
        for (const auto& [sfx, p] : grids)                  // in the full grids' order
            if (stamps[lv].contains(sfx)) files[sfx] = stamps[lv].at(sfx);
        s["files"] = files;
        write_coarse_record(root, lv, s);
    }
    std::vector<int> done_lv;
    for (const auto& [lv, sfxs] : todo) done_lv.push_back(lv);
    std::sort(done_lv.rbegin(), done_lv.rend());
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char b[128];
    std::snprintf(b, sizeof b, " (%.2f GB) in %.0f s", need / 1e9, secs);
    return root + ": " + std::to_string(written) + " grids at " + levels_text(done_lv) + b;
}

}  // namespace

int run_coarse(int argc, char** argv) {
    std::vector<std::string> outputs;
    std::vector<int> levels(kCoarseLevels.begin(), kCoarseLevels.end());
    bool force = false;
    po::options_description opts(
        "lamina coarse <output>... [options]\n\n"
        "Coarse copies of 3D outputs' grids for the launcher's Explore: '<dir>/coarse<L>/<prefix>.<suffix>' for each "
        "level L below the grid's N that divides it, then the level's record in '<prefix>.manifest.json' that vouches for "
        "them while the full grids are unchanged. A copy is the block mean (cell averages), a bitwise OR (bitmasks and flags) or the "
        "mass-weighted dispersion (the velocity dispersion). The run drivers call "
        "this after each run (COARSE_GRIDS=0: not). <output> is '<snapshot dir>/<prefix>'.\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("levels", po::value(&levels)->multitoken(), "the coarse grids' cells a side (default: 512 256; only those below N that divide it)")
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
