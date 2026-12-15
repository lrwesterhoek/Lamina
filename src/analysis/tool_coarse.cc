// lamina coarse: the coarse copies of a 3D output's grids, for the launcher's Explore (it shows a z-plane from a small
// copy at once while the full plane is read, and its 3D view averages a copy instead of the whole grid).
//
// For each level L (default 512 256) below the grid's N that divides it, every grid file '<prefix>.<suffix>' gets a
// copy '<dir>/coarse<L>/<prefix>.<suffix>' at L^3, then '<dir>/coarse<L>/<prefix>.coarse.json', which vouches for each
// copy while its full grid is unchanged (io.coarse_files). A copy is, over each block of (N/L)^3 cells:
//   mean  the mean (the cell averages a run writes: density, velocity, the face gradient: exact at L^3)
//   or    a bitwise OR (the bitmasks and flags)
//   mode  the most common class, ties to the lower class (the T-web and V-web classes)
//   mass  the velocity dispersion over the block's mass: sum_i rho_i (sigma_i^2 + (v_i - V)(v_i - V)) / sum_i rho_i,
//         V the block's density-weighted velocity (the trace and the tensor; 'mass-den' without a velocity grid)
//   mass-vel  the velocity: the block's momentum over its mass, sum_i rho_i v_i / sum_i rho_i (the mean where it holds
//         no mass); a copy weighted by other grids names them in its stamp record ('deps') and goes stale with them
// One pass over each file makes every level. The full grids are only read.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

#include "cli.h"

#include "fieldset.h"
#include "tools.h"
#include "util.h"

namespace fs = std::filesystem;

namespace lamina {

namespace {

constexpr int64_t kSlabBytes = int64_t(256) << 20;
const char* const kNoGrid[] = {".json", ".runlog", ".partial", ".lock", ".tmp", ".failed", ".txt", ".log", ".csv", ".png", ".hdf5"};
constexpr int kClasses = 16;

std::vector<std::string> grid_suffixes() {
    std::set<std::string> base;
    for (const auto& f : fields_table()) base.insert(f.suffix);
    for (const char* s : {"scalar", "scalarGrad", "velStd", "velDivMean", "velShearMean"}) base.insert(s);
    std::set<std::string> out;
    for (const auto& s : base)
        for (const char* p : {"a_", ""}) out.insert(std::string(p) + s);
    return {out.begin(), out.end()};
}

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

// Reads x-layers [s, s+k) of a grid file of n^2 x ncomp values per layer, as double.
struct LayerFile {
    FILE* f = nullptr;
    std::string path;
    int64_t n, ncomp;
    int item;
    std::vector<unsigned char> raw;
    LayerFile(const std::string& p, int64_t n_, int64_t nc, int it) : path(p), n(n_), ncomp(nc), item(it) {
        f = std::fopen(p.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + p);
    }
    ~LayerFile() {
        if (f) std::fclose(f);
    }
    // next k layers (the file is read in order)
    void next(int64_t k, std::vector<double>& out) {
        const size_t count = size_t(k * n * n * ncomp);
        raw.resize(count * size_t(item));
        if (std::fread(raw.data(), 1, raw.size(), f) != raw.size())
            throw std::runtime_error(path + ": shorter than " + std::to_string(n) + "^3 x " + std::to_string(ncomp));
        out.resize(count);
        if (item == 4) {
            const float* v = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0; i < count; i++) out[i] = double(v[i]);
        } else {
            const double* v = reinterpret_cast<const double*>(raw.data());
            for (size_t i = 0; i < count; i++) out[i] = v[i];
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
void coarsen_file(const std::string& root, const std::string& sfx, const std::string& src, std::vector<Level>& levels,
                  int64_t n, int item, int64_t ncomp, const std::string& mode) {
    std::sort(levels.begin(), levels.end(), [](const Level& a, const Level& b) { return a.lv > b.lv; });  // finest first
    const int64_t fmax = n / levels.back().lv;
    const int64_t layer = n * n * ncomp * item;
    int64_t step = std::max<int64_t>(fmax, (kSlabBytes / layer) / fmax * fmax);
    LayerFile main(src, n, ncomp, item);
    const bool mass = mode == "mass" || mode == "mass-den" || mode == "mass-vel";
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
    std::vector<double> a, d, v;
    for (int64_t s = 0; s < n; s += step) {
        const int64_t k = std::min(step, n - s);
        main.next(k, a);
        if (den) den->next(k, d);
        if (vel) vel->next(k, v);
        int64_t side = n, kk = k;               // the current resolution: kk x side x side cells
        // the current accumulators per cell
        std::vector<double> x;                  // mean: sums; or: int64 as double; mode: counts; mass: M, V(3), W(T)
        int64_t width = 0;                      // numbers per current cell
        bool fine = true;
        for (auto& L : levels) {
            const int64_t g = side / L.lv, mk = kk / g, ml = L.lv;
            std::vector<double> y;              // this level's accumulators
            if (mode == "mean") {
                width = ncomp;
                y.assign(size_t(mk * ml * ml * ncomp), 0.0);
                const std::vector<double>& srcv = fine ? a : x;
                for (int64_t p = 0; p < kk; p++)
                    for (int64_t r = 0; r < side; r++)
                        for (int64_t c = 0; c < side; c++) {
                            const size_t si = size_t(((p * side + r) * side + c) * ncomp);
                            const size_t di = size_t((((p / g) * ml + r / g) * ml + c / g) * ncomp);
                            for (int64_t q = 0; q < ncomp; q++) y[di + size_t(q)] += srcv[si + size_t(q)];
                        }
                const double div = double((n / ml) * (n / ml) * (n / ml));
                std::vector<double> o(y.size());
                for (size_t i = 0; i < y.size(); i++) o[i] = y[i] / div;
                write_values(L.out, o, item, L.path);
            } else if (mode == "or") {
                width = ncomp;
                std::vector<int64_t> yi(size_t(mk * ml * ml * ncomp), 0);
                const std::vector<double>& srcv = fine ? a : x;
                for (int64_t p = 0; p < kk; p++)
                    for (int64_t r = 0; r < side; r++)
                        for (int64_t c = 0; c < side; c++) {
                            const size_t si = size_t(((p * side + r) * side + c) * ncomp);
                            const size_t di = size_t((((p / g) * ml + r / g) * ml + c / g) * ncomp);
                            for (int64_t q = 0; q < ncomp; q++) {
                                const double val = srcv[si + size_t(q)];
                                // numpy's astype(int64): toward zero (a NaN as the minimum int64, as on arm64/x86)
                                const int64_t iv = std::isfinite(val) ? int64_t(val) : INT64_MIN;
                                yi[di + size_t(q)] |= iv;
                            }
                        }
                y.resize(yi.size());
                for (size_t i = 0; i < yi.size(); i++) y[i] = double(yi[i]);
                write_values(L.out, y, item, L.path);
            } else if (mode == "mode") {
                width = ncomp * kClasses;       // counts per class, per component
                y.assign(size_t(mk * ml * ml * width), 0.0);
                std::vector<double> first(size_t(mk * ml * ml * ncomp), std::nan(""));
                for (int64_t p = 0; p < kk; p++)
                    for (int64_t r = 0; r < side; r++)
                        for (int64_t c = 0; c < side; c++) {
                            const int64_t ci = (p * side + r) * side + c;
                            const int64_t di = ((p / g) * ml + r / g) * ml + c / g;
                            for (int64_t q = 0; q < ncomp; q++) {
                                double* cnt = &y[size_t((di * ncomp + q) * kClasses)];
                                if (fine) {
                                    const double val = a[size_t(ci * ncomp + q)];
                                    const long cls = std::isfinite(val) ? std::lround(val) : -1;
                                    if (cls >= 0 && cls < kClasses) cnt[cls] += 1.0;
                                    double& f0 = first[size_t(di * ncomp + q)];
                                    if (std::isnan(f0)) f0 = val;
                                } else {
                                    const double* src = &x[size_t((ci * ncomp + q) * kClasses)];
                                    for (int cl = 0; cl < kClasses; cl++) cnt[cl] += src[cl];
                                }
                            }
                        }
                std::vector<double> o(size_t(mk * ml * ml * ncomp));
                for (size_t i = 0; i < o.size(); i++) {
                    const double* cnt = &y[i * kClasses];
                    int best = -1;
                    for (int cl = 0; cl < kClasses; cl++)
                        if (cnt[cl] > 0 && (best < 0 || cnt[cl] > cnt[best])) best = cl;
                    o[i] = best >= 0 ? double(best) : (fine ? first[i] : 0.0);
                }
                write_values(L.out, o, item, L.path);
            } else if (mode == "mass-vel") {    // per cell M, sum rho v (3), the plain sums (3)
                width = 1 + 2 * ncomp;
                const int64_t cells = mk * ml * ml;
                y.assign(size_t(cells * width), 0.0);
                for (int64_t p = 0; p < kk; p++)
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
                                const double* X = &x[size_t(ci * width)];
                                for (int64_t q = 0; q < width; q++) Y[q] += X[q];
                            }
                        }
                std::vector<double> o(size_t(cells * ncomp));
                const double blk = double((n / ml) * (n / ml) * (n / ml));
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
                for (int64_t p = 0; p < kk; p++)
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
                for (int64_t i = 0; i < cells; i++) {
                    double* Y = &y[size_t(i * width)];
                    for (int q = 0; q < 3; q++) Y[1 + q] = Y[0] > 0 ? Y[1 + q] / Y[0] : 0.0;
                }
                // pass 2: the scatter about it, the cells' own dispersion (or the finer blocks' scatter) included
                for (int64_t p = 0; p < kk; p++)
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
            x.swap(y);
            side = ml;
            kk = mk;
            fine = false;
        }
        (void)width;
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
    for (const auto& sfx : grid_suffixes()) {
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
        std::optional<json::value> stamp = read_json_file(coarse_stamp_path(root, lv));
        for (const auto& [sfx, p] : grids) {
            const bool vouched = !force && have.count(sfx) && stamp && stamp->is_object() &&
                                 stamp->as_object().at("files").as_object().contains(sfx) &&
                                 json_str(stamp->as_object().at("files").as_object().at(sfx).as_object().at("mode")) ==
                                     copy_mode(root, sfx);
            if (vouched) keep[lv][sfx] = stamp->as_object().at("files").as_object().at(sfx);
            else todo[lv].push_back(sfx);
        }
        if (todo[lv].empty()) todo.erase(lv);
    }
    if (todo.empty()) return root + ": up to date (" + levels_text(levels) + ")";
    double need = 0;
    for (const auto& [lv, sfxs] : todo)
        for (const auto& sfx : sfxs) need += double(file_stamp(grids[sfx]).size) * std::pow(double(lv) / double(n), 3);
    const std::string parent = fs::path(root).parent_path().string();
    if (disk_free_bytes(parent.empty() ? "." : parent) < need + 1e9) {
        char b[64];
        std::snprintf(b, sizeof b, "%.1f", need / 1e9);
        throw std::runtime_error(root + ": " + parent + " needs " + b + " GB free");
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& [lv, sfxs] : todo) {
        fs::create_directories(coarse_dir(root, lv));
        std::error_code ec;
        fs::remove(coarse_stamp_path(root, lv), ec);           // nothing old stays trusted while this writes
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
                const std::string part = (fs::path(coarse_dir(root, lv)) / (fs::path(root).filename().string() + "." + sfx + ".partial")).string();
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
            fs::rename(o.path, final);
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
        s["prefix"] = fs::path(root).filename().string();
        s["level"] = lv;
        s["n"] = n;
        s["itemsize"] = sh.item;
        json::object files;
        for (const auto& [sfx, p] : grids)                  // in the full grids' order
            if (stamps[lv].contains(sfx)) files[sfx] = stamps[lv].at(sfx);
        s["files"] = files;
        write_text_atomic(coarse_stamp_path(root, lv), py_json_dumps(s, 1) + "\n");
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
        "level L below the grid's N that divides it, then '<prefix>.coarse.json' that vouches for them while the full "
        "grids are unchanged. A copy is the block mean (cell averages), a bitwise OR (bitmasks and flags), the most "
        "common class (web classes) or the mass-weighted dispersion (the velocity dispersion). The run drivers call "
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
    try {
        for (const auto& o : outputs) std::cout << write_output(o, levels, force) << std::endl;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace lamina
