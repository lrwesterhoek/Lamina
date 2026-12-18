// lamina compare: A/B a sampled-deposit grid set (--sampled) against an exact-deposit (--exact, the default) one of the
// same snapshot and grid. Reports mass conservation, empty cells, global agreement, void interiors
// (rho/rho_bar < --void-cut), the density PDF tail, smoothness and per-field summaries.
//
//     lamina compare --sim TNG300-3-Dark --snap 99 --prefix-a ps_sampled --prefix-b ps_output
//
// '--prefix-a' is the reference (sampled), '--prefix-b' the candidate (exact). The numbers are those of the Python
// tool this replaced (compare_deposits.py): numpy's pairwise sums, linear-interpolation percentiles.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "cli.h"
#include "fieldset.h"
#include "numpy_ops.h"
#include "tools.h"
#include "util.h"

namespace lamina {

namespace {

constexpr double kEmpty = 1e-12;   // a cell at or below this is empty: the tessellation is space-filling

// numpy's pairwise sum of value(i), i < n, without the array.
double pairwise(const std::function<double(int64_t)>& value, int64_t lo, int64_t n) {
    if (n < 8) {
        double r = 0;
        for (int64_t i = 0; i < n; i++) r += value(lo + i);
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = value(lo + j);
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += value(lo + i + j);
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += value(lo + i);
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise(value, lo, n2) + pairwise(value, lo + n2, n - n2);
}

// (T float or double: a float32 grid's values widened to double one by one, the same numbers as from a double copy)
template <class T>
double mean_of(const std::vector<T>& v) {
    return v.empty() ? NAN : pairwise_sum<T, double>(v.data(), int64_t(v.size())) / double(v.size());
}
double std_of(const std::vector<double>& v) {
    const double m = mean_of(v);
    return std::sqrt(pairwise([&](int64_t i) { const double d = v[size_t(i)] - m; return d * d; }, 0,
                              int64_t(v.size())) / double(v.size()));
}

// The k-th smallest value (k < v.size()), v reordered.
double kth(std::vector<double>& v, size_t k) {
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return v[k];
}
// numpy's percentile (linear), several q at once; v reordered.
std::vector<double> percentiles(std::vector<double>& v, const std::vector<double>& qs) {
    std::vector<double> out;
    const double n1 = double(v.size() - 1);
    for (double q : qs) {
        const double vi = (q / 100.0) * n1;
        const size_t lo = size_t(std::floor(vi));
        const double t = vi - double(lo);
        const double a = kth(v, lo);
        double b = a;
        if (lo + 1 < v.size()) b = *std::min_element(v.begin() + std::ptrdiff_t(lo) + 1, v.end());
        const double diff = b - a;
        out.push_back(t >= 0.5 ? b - diff * (1.0 - t) : a + diff * t);   // numpy's _lerp
    }
    return out;
}
double median_of(std::vector<double> v) {
    const size_t n = v.size(), k = n / 2;
    const double hi = kth(v, k);
    if (n % 2) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + std::ptrdiff_t(k));
    return (lo + hi) / 2.0;
}

std::string thousands(int64_t n) {
    std::string s = std::to_string(n), out;
    const int lead = int(s.size()) % 3;
    for (size_t i = 0; i < s.size(); i++) {
        if (i && (int(i) - lead) % 3 == 0) out += ',';
        out += s[i];
    }
    return out;
}
std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}
std::string pad_left(const std::string& s, size_t w) { return s.size() >= w ? s : std::string(w - s.size(), ' ') + s; }
std::string pad_right(const std::string& s, size_t w) { return s.size() >= w ? s : s + std::string(w - s.size(), ' '); }

// |b - a| / |a| over the cells (of mask) where both sets are non-empty (in double).
template <class T>
void summarize(const std::string& name, const std::vector<T>& a, const std::vector<T>& b,
               const std::vector<char>* mask = nullptr) {
    std::vector<double> r;
    for (size_t i = 0; i < a.size(); i++) {
        if (mask && !(*mask)[i]) continue;
        const double ai = double(a[i]), bi = double(b[i]);
        if (std::fabs(ai) > kEmpty && std::fabs(bi) > kEmpty) r.push_back(std::fabs(bi - ai) / std::fabs(ai));
    }
    if (r.empty()) {
        std::cout << "  " << pad_right(name, 22) << " (no cells in mask)" << std::endl;
        return;
    }
    const double mx = *std::max_element(r.begin(), r.end());
    const auto p = percentiles(r, {50, 90, 99});
    std::cout << "  " << pad_right(name, 22) << " median " << fmt("%8.2e", p[0]) << "   p90 " << fmt("%8.2e", p[1])
              << "   p99 " << fmt("%8.2e", p[2]) << "   max " << fmt("%8.2e", mx) << std::endl;
}

// mean |neighbour difference| along one axis of an n^3 grid (numpy's np.abs(np.diff(d, axis)).mean())
template <class T>
double diff_mean(const std::vector<T>& d, int64_t n, int axis) {
    const int64_t m = n - 1;
    int64_t dims[3] = {n, n, n};
    dims[axis] = m;
    const int64_t total = dims[0] * dims[1] * dims[2];
    const int64_t step = axis == 0 ? n * n : axis == 1 ? n : 1;
    auto value = [&](int64_t k) {
        const int64_t i = k / (dims[1] * dims[2]), j = (k / dims[2]) % dims[1], l = k % dims[2];
        const int64_t at = (i * n + j) * n + l;
        return std::fabs(double(d[size_t(at + step)]) - double(d[size_t(at)]));
    };
    return pairwise(value, 0, total) / double(total);
}

}  // namespace

int run_compare(int argc, char** argv) {
    std::string sim, prefix_a = "ps_sampled", prefix_b = "ps_output";
    int snap = 0;
    double void_cut = 0.2;
    po::options_description opts(
        "lamina compare --sim NAME --snap N [options]\n\n"
        "A/B a sampled-deposit grid set (--sampled) against an exact-deposit (--exact, the default) one of the same "
        "snapshot and grid: mass conservation, empty cells, void interiors, the density PDF tail and per-field "
        "summaries. '--prefix-a' is the reference (sampled), '--prefix-b' the candidate (exact).\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("sim", po::value(&sim), "simulation name (required unless LAMINA_SIM is set)")
        ("snap", po::value(&snap)->required(), "snapshot number")
        ("prefix-a", po::value(&prefix_a), "reference prefix (default ps_sampled)")
        ("prefix-b", po::value(&prefix_b), "candidate prefix (default ps_output)")
        ("void-cut", po::value(&void_cut), "rho/rho_bar below this counts as void interior (default 0.2)");
    po::options_description all;
    all.add(opts);
    po::positional_options_description pos;
    po::variables_map vm;
    if (argc > 1 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (!cli_parse("compare", argc, argv, all, pos, vm)) return 2;
    try {
        sim = require_sim(sim);
    } catch (const std::exception& e) {
        std::cerr << "lamina compare: error: " << e.what() << std::endl;
        return 2;
    }
    try {
        const std::string snapdir = snapdir_path(sim, snap);
        FieldSet fa(snapdir, "auto", true, prefix_a), fb(snapdir, "auto", true, prefix_b);
        std::cout << "A (reference): " << fa.describe() << "\nB (candidate): " << fb.describe() << "\n" << std::endl;
        if (fa.grid_n() != fb.grid_n()) {
            std::cerr << "grid mismatch: (" << fa.grid_n() << ", " << fa.grid_n() << ", " << fa.grid_n() << ") vs ("
                      << fb.grid_n() << ", " << fb.grid_n() << ", " << fb.grid_n() << ")" << std::endl;
            return 1;
        }
        // the two densities in float32 when both grids are (half the memory; every number as from double copies)
        auto report = [&](auto prec) {
            using T = decltype(prec);
            const std::vector<T> da = fa.density_mean_as<T>(), db = fb.density_mean_as<T>();
            const int64_t n = fa.grid_n();
            const double size = double(da.size());
            const double ma = mean_of(da), mb = mean_of(db);
            std::cout << "MASS CONSERVATION (grid mean of rho/rho_bar; 1.0 = exact)\n"
                      << "  A " << fmt("%.6f", ma) << "      B " << fmt("%.6f", mb) << "      difference "
                      << fmt("%.2e", std::fabs(mb - ma)) << "\n" << std::endl;

            int64_t za = 0, zb = 0;
            std::vector<double> b_where_a_empty, a_where_b_empty;
            for (size_t i = 0; i < da.size(); i++) {
                const bool ea = da[i] <= kEmpty, eb = db[i] <= kEmpty;
                za += ea;
                zb += eb;
                if (ea && !eb) b_where_a_empty.push_back(db[i]);
                if (eb && !ea) a_where_b_empty.push_back(da[i]);
            }
            std::cout << "EMPTY CELLS (rho <= 1e-12) -- a space-filling tessellation admits none\n"
                      << "  A " << pad_left(thousands(za), 12) << " (" << fmt("%6.3f", 100.0 * double(za) / size)
                      << "%)      B " << pad_left(thousands(zb), 12) << " (" << fmt("%6.3f", 100.0 * double(zb) / size) << "%)"
                      << std::endl;
            if (!b_where_a_empty.empty())
                std::cout << "  empty in A, filled in B: " << thousands(int64_t(b_where_a_empty.size()))
                          << " cells; there B has median rho/rho_bar = " << fmt("%.4g", median_of(b_where_a_empty)) << std::endl;
            if (!a_where_b_empty.empty())
                std::cout << "  empty in B, filled in A: " << thousands(int64_t(a_where_b_empty.size()))
                          << " cells; there A has median rho/rho_bar = " << fmt("%.4g", median_of(a_where_b_empty)) << std::endl;
            std::cout << std::endl;

            std::vector<char> voids(da.size()), shell(da.size()), over(da.size());
            int64_t nvoid = 0;
            for (size_t i = 0; i < da.size(); i++) {
                voids[i] = da[i] < void_cut;
                nvoid += voids[i];
                shell[i] = da[i] > 0.8 && da[i] < 1.25;
                over[i] = da[i] > 10;
            }
            const std::string void_label = "voids (rho<" + py_float_repr(void_cut) + ")";
            std::cout << "DENSITY, relative difference |B-A|/A (cells non-empty in BOTH sets)" << std::endl;
            summarize("all cells", da, db);
            summarize(void_label, da, db, &voids);
            summarize("mean-density shell", da, db, &shell);
            summarize("overdense (rho>10)", da, db, &over);
            std::cout << "  void cells: " << thousands(nvoid) << " of " << thousands(int64_t(da.size())) << " ("
                      << fmt("%.2f", 100.0 * double(nvoid) / size) << "%)\n" << std::endl;

            std::cout << "DENSITY PDF, low-density tail (fraction of cells below each threshold)\n"
                      << "  " << pad_left("threshold", 12) << "  " << pad_left("A", 12) << "  " << pad_left("B", 12) << "  "
                      << pad_left("B/A", 8) << std::endl;
            for (double t : {0.05, 0.1, 0.2, 0.3, 0.5}) {
                int64_t ca = 0, cb = 0;
                for (size_t i = 0; i < da.size(); i++) {
                    ca += da[i] < t;
                    cb += db[i] < t;
                }
                const double fa_ = double(ca) / size, fb_ = double(cb) / size;
                const double ratio = fa_ > 0 ? fb_ / fa_ : NAN;
                std::cout << "  " << fmt("%12.2f", t) << "  " << fmt("%12.6f", fa_) << "  " << fmt("%12.6f", fb_) << "  "
                          << (std::isnan(ratio) ? pad_left("nan", 8) : fmt("%8.4f", ratio)) << std::endl;
            }
            std::cout << std::endl;

            std::cout << "SMOOTHNESS (sampling noise shows up as cell-to-cell scatter)" << std::endl;
            for (const auto& [tag, d] : {std::pair<std::string, const std::vector<T>*>{"A", &da}, {"B", &db}}) {
                const double lap = diff_mean(*d, n, 0) + diff_mean(*d, n, 1) + diff_mean(*d, n, 2);
                std::vector<double> vm;
                if (nvoid) {
                    for (size_t i = 0; i < d->size(); i++)
                        if (voids[i]) vm.push_back((*d)[i]);
                } else {
                    vm.assign(d->begin(), d->end());
                }
                std::cout << "  " << tag << ": mean |neighbour difference| " << fmt("%.5f", lap / 3.0)
                          << "   void-interior scatter (std/mean) " << fmt("%.5f", std_of(vm) / std::max(mean_of(vm), 1e-30))
                          << std::endl;
            }
            std::cout << std::endl;

            for (const auto& [name, label] : {std::pair<std::string, std::string>{"divergence", "VELOCITY DIVERGENCE"},
                                              {"dispersion", "VELOCITY DISPERSION"}}) {
                if (!(fa.has(name) && fb.has(name))) continue;
                const std::string& fname = name;  // (named again: a lambda captures no structured binding before C++20)
                const std::string& flabel = label;
                auto field = [&](auto ftag) {
                    using U = decltype(ftag);
                    const auto va = fa.load_as<U>(fname), vb = fb.load_as<U>(fname);
                    std::cout << flabel << ", relative difference" << std::endl;
                    summarize("all cells", va, vb);
                    summarize(void_label, va, vb, &voids);
                    std::cout << std::endl;
                };
                if (fa.dtype_bytes(name) == 4 && fb.dtype_bytes(name) == 4) field(float(0));
                else field(double(0));
            }
        };
        if (fa.dtype_bytes("density") == 4 && fb.dtype_bytes("density") == 4) report(float(0));
        else report(double(0));

        std::cout << "Interpretation:\n"
                     "  * EMPTY CELLS is usually the decisive line. Any cell the sampled deposit leaves at\n"
                     "    zero is a sampling artifact (no sub-sample point landed inside a tetrahedron),\n"
                     "    and those cells sit in the deepest low-density regions -- exactly where a void\n"
                     "    catalogue thresholds. The exact deposit integrates the tet-cell overlap\n"
                     "    analytically and cannot produce them.\n"
                     "  * Median relative differences well below ~1e-2 everywhere would mean the sampled\n"
                     "    deposit is converged at this grid/nSub and the exact deposit buys little.\n"
                     "  * A low-density PDF tail that shrinks from A to B is the same artifact seen in the\n"
                     "    statistic that void work actually uses."
                  << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "lamina compare: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace lamina
