#include "void_shares.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "void_stats.h"

namespace lamina {

VoidShares void_shares(TableWriter& t, const OutputInput& in, const CatalogueOptions& o, const std::string& who, const std::function<void(const std::string&)>& say,
                       int64_t g, size_t kinds, const std::function<void(size_t, Grid<float>&)>& fill, bool keep_overlaps, int n_boot, uint64_t seed) {
    const double kNan = std::numeric_limits<double>::quiet_NaN();
    const CatalogueResult cr = catalogue_for(in, o, who, say);
    const VoidCatalogue& cat = cr.cat;
    const std::vector<double> r_all = r_v_mpc_of(cat, "crossing");
    std::vector<uint8_t> sel(cat.size());
    for (size_t i = 0; i < cat.size(); i++) sel[i] = cat.well_resolved[i] && std::isfinite(r_all[i]);
    if (!keep_overlaps) sel = distinct_mask(cat, sel);
    std::vector<int64_t> index;
    std::vector<Cell> cells;
    std::vector<std::array<double, 3>> centres;
    std::vector<double> r_mpc, r_cells;
    for (size_t i = 0; i < cat.size(); i++) {
        if (!sel[i]) continue;
        index.push_back(int64_t(i));
        std::array<double, 3> f{};
        Cell c{};
        for (size_t a = 0; a < 3; a++) {
            f[a] = (double(cat.coords[i][a]) + 0.5) / double(cat.frame.n);
            c[a] = std::min<int64_t>(g - 1, int64_t(f[a] * double(g)));
        }
        centres.push_back(f), cells.push_back(c);
        r_mpc.push_back(r_all[i]);
        r_cells.push_back(r_all[i] / cat.frame.cell_mpc * double(g) / double(cat.frame.n));
    }
    VoidShares out;
    out.x = {0.25, 0.5, 0.75, 1.0};
    const std::vector<double> bins = default_shell_bins(), edges = {0., std::numeric_limits<double>::max()};
    const size_t V = out.voids = index.size(), X = out.x.size(), B = bins.size(), K = kinds;
    out.inside.resize(V * X * K);
    std::vector<double> mean(K * B, kNan), lo(K * B, kNan), hi(K * B, kNan);
    Grid<float> has(3, g, g, g);
    for (size_t k = 0; k < K; k++) {
        fill(k, has);
        const std::vector<double> f = interior_single_fraction(has, cells, r_cells, out.x);
        for (size_t i = 0; i < V * X; i++) out.inside[K * i + k] = f[i];
        ProfileGrids pg;
        pg.density = &has;
        const Profiles p = profile_grids(pg, centres, r_cells, bins, 200);
        std::vector<double> r;
        for (int64_t i : p.index) r.push_back(r_mpc[size_t(i)]);
        const Stack s = stack_profiles(p, r, edges, n_boot, seed, 2);
        if (k == 0) t.attr("voids_stacked", int64_t(p.rows()));
        if (s.density.mean.size() == B)
            for (size_t b = 0; b < B; b++) mean[k * B + b] = s.density.mean[b], lo[k * B + b] = s.density.lo[b], hi[k * B + b] = s.density.hi[b];
    }
    t.i64("void_index", index);
    t.f64("void_r_v_mpc", r_mpc);
    t.f64("void_x", out.x);
    t.f64("void_inside", out.inside, {V, X, K});
    t.f64("profile_x", bins);
    t.f64("profile_mean", mean, {K, B});
    t.f64("profile_lo", lo, {K, B});
    t.f64("profile_hi", hi, {K, B});
    t.attr("catalogue", cr.file);
    t.attr("distinct", !keep_overlaps);
    return out;
}

}  // namespace lamina
