#include "box_set_pairs.h"

#include <algorithm>
#include <array>
#include <stdexcept>

#include "../base/npstats.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "../base/util.h"

namespace lamina {

MeanErr over_boxes(const std::vector<double>& v) {
    std::vector<double> x;
    for (double a : v)
        if (std::isfinite(a)) x.push_back(a);
    MeanErr r;
    if (x.empty()) return r;
    double s = 0;
    for (double a : x) s += a;
    r.mean = s / double(x.size());
    if (x.size() < 2) return r;
    double q = 0;
    for (double a : x) q += (a - r.mean) * (a - r.mean);
    r.scatter = std::sqrt(q / double(x.size() - 1));
    r.err = r.scatter / std::sqrt(double(x.size()));
    return r;
}

double left_out_error(const std::vector<double>& without_one) {
    const double n = double(without_one.size());
    if (n < 2) return NAN;
    double m = 0, q = 0;
    for (double x : without_one) m += x / n;
    for (double x : without_one) q += (x - m) * (x - m);
    return std::sqrt(q * (n - 1) / n);
}

// ---------------------------------------------------------------- the changes
namespace {

constexpr int kNoBin = -1;

// one box: every number of it that is compared, and the sums of its stacked profiles
struct Measured {
    std::vector<double> value;                 // as kNumbers
    std::vector<double> bin, cum;              // the counts of its voids per size
    // [profile][row * shells + shell]: the sum over the voids of a row and how many; the last row has them all
    std::array<std::vector<double>, 3> sum, num;
    std::vector<double> streams, streams_num;  // the multi-stream share of the volume around them, likewise (all voids)
};

struct Number {
    const char *name, *label;
};
// what is compared, in the order of the figure
const Number kNumbers[] = {{"multi_stream", "multi-stream volume"}, {"multi_stream_in_voids", "multi-stream volume in voids"}, {"voids", "number of voids"},
                           {"r_v", "void radius"}, {"depth", "central depth"}, {"c_a", "axis ratio c/a"},
                           {"touched", "folded volume"}, {"touched_in_voids", "folded volume in voids"}};
const char* const kProfiles[] = {"density", "v_r", "single"};

double median_of(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    return v.empty() ? NAN : np_median(v);
}

struct Bins {
    std::vector<double> edges, radii, shells, rows, stream_shells;
    double box_mpc = 0, sigma_mpc = 0, spacing_mpc = 0;
    int64_t n_grid = 0;
    bool operator==(const Bins& o) const {
        auto near = [](const std::vector<double>& a, const std::vector<double>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); i++)
                if (!(std::abs(a[i] - b[i]) <= 1e-6 * std::abs(b[i]))) return false;
            return true;
        };
        return near(edges, o.edges) && near(radii, o.radii) && near(shells, o.shells) && near(rows, o.rows) && near({box_mpc, sigma_mpc}, {o.box_mpc, o.sigma_mpc}) &&
               n_grid == o.n_grid;
    }
};

Measured measure(const PairedTables& t, Bins& bins) {
    const TableReader pop(t.population), prof(t.profiles), cat(t.voids);
    bins.edges = pop.f64("edges_mpc"), bins.radii = pop.f64("radii_mpc");
    bins.shells = prof.f64("bins"), bins.rows = prof.f64("default_edges");
    bins.box_mpc = pop.attr_f64("box_mpc"), bins.sigma_mpc = pop.attr_f64("sigma_mpc");
    bins.n_grid = pop.attr_i64("n_grid") * pop.attr_i64("catalogue_coarsen");
    Measured m;
    // the mean over the voids of what has several streams within their radii
    auto within = [](const std::vector<double>& x, const std::vector<double>& f) {
        std::vector<double> v;
        for (size_t k = 0; k < x.size(); k++)
            if (std::abs(x[k] - 1.) < 1e-9)
                for (size_t i = k; i < f.size(); i += x.size()) v.push_back(f[i]);
        return over_boxes(v).mean;
    };
    double multi = NAN, multi_inside = NAN;
    if (!t.streams.empty()) {
        const TableReader st(t.streams);
        multi = st.f64("volume_fraction").at(0);
        multi_inside = within(st.f64("void_x"), st.f64("void_inside"));
        bins.stream_shells = st.f64("profile_x"), bins.spacing_mpc = st.attr_f64("spacing_mpc");
        const double n = double(st.attr_i64("voids_stacked"));
        for (double x : st.f64("profile_mean")) m.streams.push_back(std::isfinite(x) ? n * x : 0.), m.streams_num.push_back(std::isfinite(x) ? n : 0.);
    }
    // the shape of the voids that are counted
    std::vector<double> c_a;
    const std::vector<double> axes = cat.f64("voids/axis_ratios"), r_v = cat.f64("voids/r_v_cells");
    const std::vector<int64_t> distinct = cat.i64("voids/distinct");
    for (size_t i = 0; i < r_v.size(); i++)
        if (distinct[i] && std::isfinite(r_v[i]) && axes[2 * i + 1] > 0.) c_a.push_back(axes[2 * i + 1]);
    m.value = {multi, multi_inside, double(pop.attr_i64("n_counted")), median_of(pop.f64("r_v")), -median_of(pop.f64("delta_counted")), median_of(c_a),
               1. - prof.attr_f64("single_box"), prof.has("single_interior") ? 1. - within(prof.f64("interior_x"), prof.f64("single_interior")) : NAN};
    for (int64_t n : pop.i64("abundance_count_bin")) m.bin.push_back(double(n));
    for (int64_t n : pop.i64("abundance_count_cum")) m.cum.push_back(double(n));
    const std::vector<double> r = prof.f64("r_mpc");
    const size_t ns = bins.shells.size(), nr = bins.rows.size();        // (the bins and the row of them all)
    for (size_t k = 0; k < std::size(kProfiles); k++) {
        const std::string name = std::string("profile_") + kProfiles[k];
        m.sum[k].assign(nr * ns, 0.), m.num[k].assign(nr * ns, 0.);
        if (r.empty() || !prof.has(name)) continue;
        const std::vector<double> v = prof.f64(name);
        if (v.size() != r.size() * ns) throw std::runtime_error(t.profiles + ": profiles of another shape");
        for (size_t t0 = 0; t0 < r.size(); t0++) {
            int row = kNoBin;
            for (size_t i = 0; i + 1 < nr; i++)
                if (r[t0] >= bins.rows[i] && r[t0] < bins.rows[i + 1]) row = int(i);
            for (size_t j = 0; j < ns; j++) {
                const double x = v[t0 * ns + j];
                if (!std::isfinite(x)) continue;
                for (int i : {row, int(nr) - 1})
                    if (i != kNoBin) m.sum[k][size_t(i) * ns + j] += x, m.num[k][size_t(i) * ns + j] += 1.;
            }
        }
    }
    return m;
}

// b / a - 1 of two totals, and its error from leaving out one pair at a time
struct Change {
    double value = NAN, err = NAN;
};
Change change_of(const std::vector<double>& a, const std::vector<double>& b) {
    double A = 0, B = 0;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); i++)
        if (std::isfinite(a[i]) && std::isfinite(b[i])) A += a[i], B += b[i], n++;
    Change c;
    if (!n || A == 0.) return c;
    c.value = B / A - 1.;
    std::vector<double> left;
    for (size_t i = 0; i < a.size(); i++)
        if (std::isfinite(a[i]) && std::isfinite(b[i])) {
            if (A - a[i] == 0.) return c;      // (one pair has them all: no error)
            left.push_back((B - b[i]) / (A - a[i]) - 1.);
        }
    c.err = left_out_error(left);
    return c;
}

std::string percent(const Change& c) {
    if (!std::isfinite(c.value)) return "unknown";
    auto digits = [](double v, int d) {
        char b[48];
        std::snprintf(b, sizeof b, "%+.*f", d, v);
        return std::string(b);
    };
    const int d = !std::isfinite(c.err) ? 1 : c.err >= 0.1 ? 0 : c.err >= 0.01 ? 1 : 2;
    return digits(100 * c.value, d) + (std::isfinite(c.err) ? " +- " + digits(100 * c.err, d).substr(1) : std::string()) + "%";
}

}  // namespace

std::string compare_sets(const SetPair& p, const std::string& out) {
    const size_t nb = p.seeds.size();
    if (!nb) throw std::runtime_error("no boxes to compare");
    std::vector<Measured> a, b;                // the partner's boxes, and the set's
    Bins bins;
    for (size_t i = 0; i < nb; i++) {
        Bins here, there;
        a.push_back(measure(p.with[i], there));
        b.push_back(measure(p.of[i], here));
        if (!i) bins = here;
        if (!(bins.spacing_mpc > 0.) && here.spacing_mpc > 0. && there.spacing_mpc > 0.) bins.spacing_mpc = here.spacing_mpc, bins.stream_shells = here.stream_shells;
        for (const Bins* k : {&here, &there})
            if (k->spacing_mpc > 0. && bins.spacing_mpc > 0. && std::abs(k->spacing_mpc / bins.spacing_mpc - 1.) > 1e-6)
                throw std::runtime_error("the multi-stream volume of seed " + std::to_string(p.seeds[i]) + " was counted with other particles than the first box's");
        if (!(here == bins) || !(there == bins))
            throw std::runtime_error("the tables of seed " + std::to_string(p.seeds[i]) + " have other bins than the first box's: they cannot be compared");
    }
    const TableReader pop(p.of[0].population), pop_with(p.with[0].population);
    TableWriter tw(out);
    tw.attr("format", "lamina-box-set-pairs-1");
    tw.attr("n_pairs", int64_t(nb));
    tw.attr("box_mpc", bins.box_mpc), tw.attr("sigma_mpc", bins.sigma_mpc), tw.attr("n_grid", bins.n_grid);
    tw.attr("redshift", p.z), tw.attr("redshift_with", p.z_with);
    tw.attr("match", p.match);
    tw.attr("model", p.model.words(p.model_with)), tw.attr("model_with", p.model_with.words(p.model));
    tw.attr("growth", p.model.growth(p.z)), tw.attr("growth_with", p.model_with.growth(p.z_with));      // sigma_8 of the linear field
    tw.attr("with", p.folder_with);
    std::string source;
    const theory::Cosmo cosmo = theory::read_cosmology(pop, &source);
    theory::write_cosmology(tw, cosmo, source);
    tw.i64("seeds", std::vector<int64_t>(p.seeds.begin(), p.seeds.end()));

    // the numbers: every box's own in both sets, the change of each pair and of them all
    const size_t nq = std::size(kNumbers);
    std::vector<std::string> names, labels;
    std::vector<double> va(nq * nb), vb(nq * nb), each(nq * nb, NAN), value(nq), err(nq), scatter(nq);
    std::vector<Change> total;
    for (size_t q = 0; q < nq; q++) {
        names.push_back(kNumbers[q].name), labels.push_back(kNumbers[q].label);
        std::vector<double> x, y, c;
        for (size_t i = 0; i < nb; i++) {
            x.push_back(va[q * nb + i] = a[i].value[q]), y.push_back(vb[q * nb + i] = b[i].value[q]);
            if (x.back() != 0.) each[q * nb + i] = y.back() / x.back() - 1.;
            c.push_back(each[q * nb + i]);
        }
        total.push_back(change_of(x, y));
        value[q] = total.back().value, err[q] = total.back().err, scatter[q] = over_boxes(c).scatter;
    }
    tw.strings("names", names), tw.strings("labels", labels);
    tw.f64("boxes_with", va, {hsize_t(nq), hsize_t(nb)}), tw.f64("boxes", vb, {hsize_t(nq), hsize_t(nb)});
    tw.f64("change_boxes", each, {hsize_t(nq), hsize_t(nb)});
    tw.f64("change", value), tw.f64("change_err", err), tw.f64("change_scatter", scatter);

    // the voids of each size
    tw.f64("edges_mpc", bins.edges), tw.f64("radii_mpc", bins.radii);
    for (const auto& [name, part] : {std::pair<std::string, std::vector<double> Measured::*>{"dn_dlnr", &Measured::bin}, {"n_cum", &Measured::cum}}) {
        const size_t n = (a[0].*part).size();
        std::vector<int64_t> na(n, 0), nb_(n, 0);
        std::vector<double> v(n), e(n);
        for (size_t j = 0; j < n; j++) {
            std::vector<double> x, y;
            for (size_t i = 0; i < nb; i++) {
                x.push_back((a[i].*part).at(j)), y.push_back((b[i].*part).at(j));
                na[j] += std::llround(x.back()), nb_[j] += std::llround(y.back());
            }
            const Change c = change_of(x, y);
            v[j] = c.value, e[j] = c.err;
        }
        tw.i64(name + "_count_with", na), tw.i64(name + "_count", nb_);
        tw.f64(name + "_change", v), tw.f64(name + "_change_err", e);
    }

    // the stacked profiles per range of sizes (the last row: every void), in both sets, and their difference; of a share of the
    // volume the change too
    const size_t ns = bins.shells.size(), nr = bins.rows.size();
    tw.f64("bins", bins.shells), tw.f64("profile_edges", bins.rows);
    struct Stack {
        std::vector<double> a, b, a_err, b_err, difference, difference_err, change, change_err;
    };
    // sums and counts of box i in the partner's set and in this one
    auto stack = [](const std::vector<size_t>& pairs, size_t cells, auto&& sum_a, auto&& num_a, auto&& sum_b, auto&& num_b) {
        Stack k;
        for (auto* v : {&k.a, &k.b, &k.a_err, &k.b_err, &k.difference, &k.difference_err, &k.change, &k.change_err}) v->assign(cells, NAN);
        for (size_t c = 0; c < cells; c++) {
            double Sa = 0, Na = 0, Sb = 0, Nb = 0;
            size_t with_voids = 0;             // (the pairs that have some here: one alone says nothing of the scatter)
            for (size_t i : pairs) {
                Sa += sum_a(i, c), Na += num_a(i, c), Sb += sum_b(i, c), Nb += num_b(i, c);
                with_voids += num_a(i, c) > 0 && num_b(i, c) > 0;
            }
            if (Na > 0) k.a[c] = Sa / Na;
            if (Nb > 0) k.b[c] = Sb / Nb;
            if (!(Na > 0 && Nb > 0)) continue;
            k.difference[c] = k.b[c] - k.a[c];
            if (k.a[c] > 0) k.change[c] = k.b[c] / k.a[c] - 1.;
            std::vector<double> la, lb, ld, lc;
            for (size_t i : pairs) {
                const double na = Na - num_a(i, c), n2 = Nb - num_b(i, c);
                if (!(na > 0 && n2 > 0)) continue;
                la.push_back((Sa - sum_a(i, c)) / na), lb.push_back((Sb - sum_b(i, c)) / n2), ld.push_back(lb.back() - la.back());
                if (la.back() > 0) lc.push_back(lb.back() / la.back() - 1.);
            }
            if (with_voids < 2) continue;
            k.a_err[c] = left_out_error(la), k.b_err[c] = left_out_error(lb), k.difference_err[c] = left_out_error(ld);
            if (k.a[c] > 0 && lc.size() == la.size()) k.change_err[c] = left_out_error(lc);
        }
        return k;
    };
    auto any = [](const std::vector<double>& v) { return std::any_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }); };
    auto write = [&](const std::string& name, const Stack& k, const std::vector<hsize_t>& dims) {
        tw.f64(name + "_with", k.a, dims), tw.f64(name + "_with_err", k.a_err, dims);
        tw.f64(name, k.b, dims), tw.f64(name + "_err", k.b_err, dims);
        tw.f64(name + "_difference", k.difference, dims), tw.f64(name + "_difference_err", k.difference_err, dims);
    };
    std::vector<size_t> all, counted;           // the pairs; those that counted their streams
    for (size_t i = 0; i < nb; i++) {
        all.push_back(i);
        if (!a[i].streams.empty() && !b[i].streams.empty()) counted.push_back(i);
    }
    for (size_t q = 0; q < std::size(kProfiles); q++) {
        const Stack k = stack(all, nr * ns, [&](size_t i, size_t c) { return a[i].sum[q][c]; }, [&](size_t i, size_t c) { return a[i].num[q][c]; },
                              [&](size_t i, size_t c) { return b[i].sum[q][c]; }, [&](size_t i, size_t c) { return b[i].num[q][c]; });
        if (any(k.difference)) write(kProfiles[q], k, {hsize_t(nr), hsize_t(ns)});
        if (q) continue;
        std::vector<int64_t> count_a(nr, 0), count_b(nr, 0);
        for (size_t r = 0; r < nr; r++)
            for (size_t j = 0; j < ns; j++) {
                double Na = 0, Nb = 0;
                for (size_t i = 0; i < nb; i++) Na += a[i].num[q][r * ns + j], Nb += b[i].num[q][r * ns + j];
                count_a[r] = std::max(count_a[r], int64_t(Na)), count_b[r] = std::max(count_b[r], int64_t(Nb));
            }
        tw.i64("profile_count_with", count_a), tw.i64("profile_count", count_b);
    }
    // the multi-stream volume around all voids: of the pairs that counted it
    if (!counted.empty()) {
        const Stack k = stack(counted, bins.stream_shells.size(), [&](size_t i, size_t c) { return a[i].streams.at(c); }, [&](size_t i, size_t c) { return a[i].streams_num.at(c); },
                              [&](size_t i, size_t c) { return b[i].streams.at(c); }, [&](size_t i, size_t c) { return b[i].streams_num.at(c); });
        if (any(k.difference)) {
            tw.attr("multi_stream_spacing_mpc", bins.spacing_mpc);
            tw.f64("multi_stream_bins", bins.stream_shells);
            write("multi_stream", k, {});
            tw.f64("multi_stream_change", k.change), tw.f64("multi_stream_change_err", k.change_err);
        }
    }
    tw.close();
    const auto pairs = [](size_t n) { return std::to_string(n) + (n == 1 ? " pair" : " pairs"); };
    const size_t with_streams = counted.size();
    const std::string first = !with_streams ? "cells that a fold reaches " + percent(total[6]) + ", " + percent(total[7]) + " in the voids"
                                            : "multi-stream volume " + percent(total[0]) + (with_streams < nb ? " (" + pairs(with_streams) + ")" : std::string()) + ", " + percent(total[1]) + " in the voids";
    return pairs(nb) + ": " + first + ", number of voids " + percent(total[2]) + ", radius " + percent(total[3]) + ", depth " + percent(total[4]) + ", c/a " + percent(total[5]);
}

}  // namespace lamina
