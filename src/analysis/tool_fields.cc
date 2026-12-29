// lamina fields: what the field figure scripts measured on the smoothed density contrast of one output, with the Python
// pipeline's products (pipeline.SnapshotProducts) as the reference: the critical points (critical.find_critical_points:
// minima and maxima over the footprint box, saddles where the gradient is small and locally smallest, typed by the
// Hessian's negative eigenvalues), the Hessian's eigenvalues on the three middle slices (eigen_slices), the contrast and
// the potential on those slices (delta_slices, phi_slices), the potential's maxima (phi_maxima) and, with --tidal, the
// tidal tensor's eigen-frame at every void of the output's catalogue (plot_tidal_correlation.tidal_frame_at). The
// derivatives come from double precision transforms (spectrum3d.h; FFTW's float32 ones with --python, as Python), so
// they agree with numpy's to the transform's rounding; everything else is numpy's arithmetic. One HDF5 table, next to the
// grids (else in the cache folder), reused while the grid and the settings are the same.
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <tuple>
#include <string>
#include "../posix_compat.h"
#include <vector>

#include <omp.h>

#include "cli.h"
#include "fields_table.h"
#include "grid_input.h"
#include "ndfilter.h"
#include "numpy_ops.h"
#include "pairwise_omp.h"
#include "smooth3d.h"
#include "spectral.h"
#include "spectrum3d.h"
#include "table_io.h"
#include "tools.h"
#include "util.h"
#include "void_source.h"
#include "voids.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

constexpr const char* kFormat = "lamina-fields-1";
constexpr double kPerCell = 23.0;        // bytes a cell at the most: the contrast, its transform and the potential

void say(const std::string& s) { std::cerr << s << std::endl; }

// np.mean / np.std of a float32 array (axis None): float32 pairwise sums, each divided by the count in double and
// rounded to float32 (numpy's _mean / _var with an intp count), the deviations squared in float32
void mean_std(const Grid<float>& g, double& mean, double& std_dev) {
    const int64_t n = g.size();
    const float m = float(double(pairwise_parallel<float>([&](int64_t i) { return g.v[size_t(i)]; }, n)) / double(n));
    auto square = [&](int64_t i) {
        const float x = g.v[size_t(i)] - m;
        return x * x;
    };
    const float var = float(double(pairwise_parallel<float>(square, n)) / double(n));
    mean = double(m);
    std_dev = double(std::sqrt(var));
}

std::vector<uint8_t> mask_of(const std::vector<Cell>& cells, const Grid<float>& like) {
    std::vector<uint8_t> m(size_t(like.size()), 0);
    for (const Cell& c : cells) m[size_t(like.idx(c[0], c[1], c[2]))] = 1;
    return m;
}

// the six Hessian components at 'cells' (row-major 3x3 per cell) from a spectrum, in the spectrum's spacing
template <class S>
std::vector<double> hessian_at(S& spec, const std::vector<Cell>& cells) {
    std::vector<double> H(cells.size() * 9, 0.0);
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++) {
            const std::vector<double> d2 = spec.second_derivative_at(a, b, cells);
            for (size_t i = 0; i < cells.size(); i++) H[i * 9 + size_t(a * 3 + b)] = H[i * 9 + size_t(b * 3 + a)] = d2[i];
        }
    return H;
}

// spectral.h's double spectrum with our own transforms (spectrum3d.h), as far as the table asks for it
struct OwnSpectrum {
    explicit OwnSpectrum(const Grid<float>& grid) : g(grid) {}
    const Grid<float>& g;
    Grid<float> first_derivative(int a) {
        Grid<float> d = large_grid<float>(3, g.n0, g.n1, g.n2);
        slope_of(g, a, d.v.data());
        return d;
    }
};

std::vector<double> matrices(const std::vector<double>& h6) {
    static constexpr int kAb[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
    const size_t n = h6.size() / 6;
    std::vector<double> H(n * 9);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 6; c++)
            H[i * 9 + size_t(kAb[c][0] * 3 + kAb[c][1])] = H[i * 9 + size_t(kAb[c][1] * 3 + kAb[c][0])] = h6[i * 6 + size_t(c)];
    return H;
}

Grid<float> potential(OwnSpectrum& s, double cell_mpc, double rho_bar) {
    Grid<float> phi = large_grid<float>(3, s.g.n0, s.g.n1, s.g.n2);
    Fourier3D f(s.g);
    potential_of(f, s.g.n0, s.g.n1, s.g.n2, cell_mpc, rho_bar, phi.v.data(), true);
    return phi;
}

// eigenvalues (ascending, n x 3) and eigenvectors (n x 3 x 3, columns) of the matrices
void eigen_all(const std::vector<double>& H, size_t n, std::vector<double>& ev, std::vector<double>* evec) {
    ev.assign(n * 3, 0.0);
    if (evec) evec->assign(n * 9, 0.0);
#pragma omp parallel
    {
        SymmetricEigen eig(3);
        std::array<double, 3> e{};
        std::array<double, 9> v{};
#pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            eig.solve(&H[i * 9], e, v);
            for (int a = 0; a < 3; a++) ev[i * 3 + size_t(a)] = e[size_t(a)];
            if (evec)
                for (int a = 0; a < 9; a++) (*evec)[i * 9 + size_t(a)] = v[size_t(a)];
        }
    }
}

std::vector<int64_t> flat(const std::vector<Cell>& c) {
    std::vector<int64_t> out;
    out.reserve(c.size() * 3);
    for (const Cell& x : c) out.insert(out.end(), x.begin(), x.end());
    return out;
}

// the cells of the middle slice normal to axis d (extract_2d_slice: index n // 2), row-major over the other two axes
std::vector<Cell> slice_cells(int64_t n, int d) {
    std::vector<Cell> out;
    out.reserve(size_t(n * n));
    const int64_t m = n / 2;
    for (int64_t u = 0; u < n; u++)
        for (int64_t v = 0; v < n; v++) out.push_back(d == 0 ? Cell{m, u, v} : d == 1 ? Cell{u, m, v} : Cell{u, v, m});
    return out;
}

// the Hessian at 'cells', then in every cell of the three middle slices (slice_cells)
template <class S>
std::vector<double> hessian_at_and_on_slices(S& spec, std::vector<Cell> cells, int64_t n) {
    for (int d = 0; d < 3; d++) {
        const std::vector<Cell> sc = slice_cells(n, d);
        cells.insert(cells.end(), sc.begin(), sc.end());
    }
    return hessian_at(spec, cells);
}
std::vector<double> hessian_at_and_on_slices(OwnSpectrum& s, const std::vector<Cell>& cells, int64_t) {
    std::vector<double> h6 = hessian_at_cells(s.g, cells);
    const std::vector<double> slices = hessian_on_middle_layers(s.g);
    h6.insert(h6.end(), slices.begin(), slices.end());
    return matrices(h6);
}

std::vector<double> values_at(const Grid<float>& g, const std::vector<Cell>& cells) {
    std::vector<double> out(cells.size());
    for (size_t i = 0; i < cells.size(); i++) out[i] = double(g(cells[i][0], cells[i][1], cells[i][2]));
    return out;
}

// float32 values as the table's float64 (exactly)
std::vector<double> slice_values(const Grid<float>& g, int d) { return values_at(g, slice_cells(g.n0, d)); }

bool writable_dir(const fs::path& d) { return access(d.generic_string().c_str(), W_OK) == 0; }

}  // namespace

std::string fields_table(const FieldsRequest& r) {
    const std::string& path = r.path;
    const std::string& out = r.out;
    const double grad_threshold = r.grad_threshold;
    const bool tidal = r.tidal;
    if (r.o.sparse) throw std::runtime_error("no --sparse for the fields' own table: its extrema are of a box of whole cells");
    InputOverrides ov = r.ov;
    if (r.box_mpc > 0) ov.box_mpc = r.box_mpc;
    ov.estimator = r.estimator;
    {
        const OutputInput in = find_output(path, ov);
        if (in.dim != 3 || !in.frame.periodic || in.kind != "grids") {
            throw std::runtime_error(in.root + ": the fields need a periodic 3D grid set");
        }
        // the cells it is measured in: the catalogue's, a block average where the grid does not fit in memory
        const CatalogueOptions o = r.o.whole ? r.o : with_blocks(in, r.o);
        const int k = std::max(1, o.coarsen);
        if (in.n % k) throw std::runtime_error("the grid's " + std::to_string(in.n) + " cells do not divide into blocks of " + std::to_string(k));
        const double cell = in.frame.cell_mpc * k;
        const bool production = !(o.smooth_mpc > 0) && !(o.smooth_cells > 0);
        const double sigma_mpc = smoothing_mpc(in, o), sigma = sigma_cells_at(in, o, sigma_mpc, k);
        const int fp = o.footprint > 0 ? o.footprint : (o.smooth_cells > 0 ? 11 : footprint_for(sigma));
        const std::string hessian = o.python ? "float" : "double";
        std::string tag;
        if (!production) tag += "_s" + fmt_g(sigma_mpc) + "Mpc";
        if (k > 1) tag += "_avg" + std::to_string(k);
        if (o.python) tag += "_py";
        fs::path file = out;
        if (file.empty()) {
            const fs::path near = in.root + ".fields" + tag + ".h5";
            if (o.cache_dir.empty() && writable_dir(near.parent_path())) file = near;
            else {
                const fs::path dir = o.cache_dir.empty() ? fs::path(cache_root()) / "fields" : fs::path(o.cache_dir);
                fs::create_directories(dir);
                char hx[20];
                std::snprintf(hx, sizeof hx, "%016zx", std::hash<std::string>{}(in.root));
                file = dir / (fs::path(in.root).filename().generic_string() + "_" + hx + tag + ".h5");
            }
        }
        // the catalogue first (for --tidal): its file is part of what the table is checked against
        CatalogueResult cr;
        if (tidal) {
            CatalogueOptions co = o;
            co.no_raw = co.no_extrema = false;
            co.out.clear();
            co.force = false;
            cr = catalogue_for(in, co, "lamina fields, catalogue", say);
        }
        // reuse
        if (!o.force && fs::is_regular_file(file)) {
            try {
                TableReader t(file.generic_string());
                bool ok = t.attr_str("format") == kFormat && t.attr_str("grid") == in.density_path &&
                          t.attr_i64("grid_size") == in.stamp.at(0) && t.attr_i64("grid_mtime_ns") == in.stamp.at(1) &&
                          t.attr_f64("cell_mpc") == cell && t.attr_f64("box_mpc") == in.full_box_mpc &&
                          t.attr_f64("sigma_cells") == sigma && t.attr_i64("footprint") == fp &&
                          t.attr_f64("gradient_threshold") == grad_threshold && t.attr_str("hessian") == hessian;
                if (ok && tidal) ok = t.has("tidal_eigenvalues") && t.attr_str("catalogue") == cr.file &&
                                     t.attr_i64("catalogue_voids") == int64_t(cr.cat.size()) &&
                                     t.attr_i64("catalogue_mtime_ns") == file_stamp(cr.file).mtime_ns;
                if (ok) {
                    say("lamina fields: " + file.generic_string() + " (cached)");
                    return file.generic_string();
                }
            } catch (const std::exception&) {
            }
        }
        need_whole_grid(in, o, "the critical points need", kPerCell);
        say("lamina fields: " + in.root + ": " + std::to_string(in.n / k) + "^3 cells" +
            (k > 1 ? " (blocks of " + std::to_string(k) + " averaged)" : "") + ", sigma " + fmt_g(sigma) + " cells = " +
            fmt_g(sigma * cell, 4) + " Mpc, footprint " + std::to_string(fp));
        StageClock clock;
        // the smoothed contrast (pipeline.delta_smoothed) and the density's mean (SnapshotProducts.density_mean)
        Grid<float> delta = read_density(in, k);
        const float rho_mean = density_contrast_inplace(delta);
        gaussian_smooth(delta, sigma, Edge::wrap);
        clock.mark("smooth");
        double field_mean = 0, field_std = 0;
        mean_std(delta, field_mean, field_std);
        // minima and maxima over the footprint box
        const std::vector<Cell> minima = local_extrema(delta, fp, true, false);
        const std::vector<Cell> maxima = local_extrema(delta, fp, true, true);
        clock.mark("extrema");
        auto run = [&](auto& spec) {
            // |grad delta| (float32: g2 = gx gx + gy gy + gz gz, then its root), the saddle candidates: below the
            // threshold of the largest and the largest of gmax - |grad| over the footprint box, not an extremum
            Grid<float> g2;
            for (int a = 0; a < 3; a++) {
                Grid<float> g = spec.first_derivative(a);
                if (a == 0) {
#pragma omp parallel for schedule(static)
                    for (int64_t i = 0; i < g.size(); i++) g.v[size_t(i)] = g.v[size_t(i)] * g.v[size_t(i)];
                    g2 = std::move(g);
                } else {
#pragma omp parallel for schedule(static)
                    for (int64_t i = 0; i < g.size(); i++) g2.v[size_t(i)] = g2.v[size_t(i)] + g.v[size_t(i)] * g.v[size_t(i)];
                }
            }
            float gmax = -std::numeric_limits<float>::infinity();
#pragma omp parallel for reduction(max : gmax) schedule(static)
            for (int64_t i = 0; i < g2.size(); i++) {
                g2.v[size_t(i)] = std::sqrt(g2.v[size_t(i)]);
                gmax = std::max(gmax, g2.v[size_t(i)]);
            }
            clock.mark("gradient");
            std::vector<uint8_t> cand(size_t(g2.size()), 0);
            const float thr = float(grad_threshold);
            const std::vector<uint8_t> is_min = mask_of(minima, delta), is_max = mask_of(maxima, delta);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < g2.size(); i++) {
                const float gn = gmax > 0 ? g2.v[size_t(i)] / gmax : g2.v[size_t(i)];
                cand[size_t(i)] = gn < thr;
                g2.v[size_t(i)] = gmax - g2.v[size_t(i)];         // inv
            }
            std::vector<Cell> sad;
            for (const Cell& c : local_extrema(g2, fp, true, true)) {
                const size_t i = size_t(g2.idx(c[0], c[1], c[2]));
                if (cand[i] && !is_min[i] && !is_max[i]) sad.push_back(c);
            }
            g2.release();
            cand.clear();
            cand.shrink_to_fit();
            clock.mark("saddles");
            // the Hessian at the extrema, the saddle candidates and on the three middle slices
            std::vector<Cell> cells = minima;
            cells.insert(cells.end(), maxima.begin(), maxima.end());
            cells.insert(cells.end(), sad.begin(), sad.end());
            const size_t n_pts = cells.size();
            const std::vector<double> H = hessian_at_and_on_slices(spec, cells, delta.n0);
            std::vector<double> ev;
            eigen_all(H, H.size() / 9, ev, nullptr);
            clock.mark("hessian");
            // the potential of the smoothed contrast (pipeline.phi: per Mpc, the density's mean as rho_bar)
            Grid<float> phi = potential(spec, cell, double(rho_mean));
            return std::make_tuple(std::move(sad), n_pts, std::move(ev), std::move(phi));
        };
        std::vector<Cell> saddles;
        size_t n_pts = 0;
        std::vector<double> ev;
        Grid<float> phi;
        if (o.python) {
            Spectrum spec(delta);
            std::tie(saddles, n_pts, ev, phi) = run(spec);
        } else {
            OwnSpectrum spec(delta);
            std::tie(saddles, n_pts, ev, phi) = run(spec);
        }
        clock.mark("potential");
        const std::vector<Cell> phi_max = local_extrema(phi, fp, true, true);
        // the table
        TableWriter t(file.generic_string());
        t.attr("format", kFormat);
        t.attr("grid", in.density_path);
        t.attr("grid_size", in.stamp.at(0));
        t.attr("grid_mtime_ns", in.stamp.at(1));
        t.attr("sim", in.sim);
        t.attr("snap", in.snap);
        t.attr("method", in.method);
        t.attr("prefix", in.prefix);
        t.attr("n_grid", in.n / k);
        if (k > 1) t.attr("coarsen", k);
        t.attr("cell_mpc", cell);
        t.attr("box_mpc", in.full_box_mpc);
        t.attr("sigma_cells", sigma);
        t.attr("sigma_mpc", sigma * cell);
        t.attr("footprint", fp);
        t.attr("gradient_threshold", grad_threshold);
        t.attr("hessian", hessian);
        t.attr("field_mean", field_mean);
        t.attr("field_std", field_std);
        t.attr("density_mean", double(rho_mean));
        auto put_points = [&](const std::string& name, const std::vector<Cell>& c, size_t first) {
            t.i64(name + "_coords", flat(c), {hsize_t(c.size()), 3});
            t.f64(name + "_values", values_at(delta, c));
            std::vector<double> e(ev.begin() + long(first * 3), ev.begin() + long((first + c.size()) * 3));
            t.f64(name + "_eigenvalues", e, {hsize_t(c.size()), 3});
        };
        put_points("minima", minima, 0);
        put_points("maxima", maxima, minima.size());
        // the saddles, by their number of negative eigenvalues (1 or 2)
        {
            const size_t first = minima.size() + maxima.size();
            for (int want : {1, 2}) {
                std::vector<Cell> c;
                std::vector<double> e;
                for (size_t i = 0; i < saddles.size(); i++) {
                    int neg = 0;
                    for (int a = 0; a < 3; a++) neg += ev[(first + i) * 3 + size_t(a)] < 0;
                    if (neg != want) continue;
                    c.push_back(saddles[i]);
                    for (int a = 0; a < 3; a++) e.push_back(ev[(first + i) * 3 + size_t(a)]);
                }
                const std::string name = "saddle" + std::to_string(want);
                t.i64(name + "_coords", flat(c), {hsize_t(c.size()), 3});
                t.f64(name + "_values", values_at(delta, c));
                t.f64(name + "_eigenvalues", e, {hsize_t(c.size()), 3});
            }
        }
        // the slices: eigenvalues (float32, as hessian_slice), their sum and product; the contrast and the potential
        const int64_t n = delta.n0;
        for (int d = 0; d < 3; d++) {
            const size_t first = n_pts + size_t(d) * size_t(n * n);
            std::vector<double> l1(size_t(n * n)), l2(l1.size()), l3(l1.size()), tr(l1.size()), det(l1.size());
            for (size_t i = 0; i < l1.size(); i++) {
                const double* e = &ev[(first + i) * 3];
                l1[i] = double(float(e[0]));
                l2[i] = double(float(e[1]));
                l3[i] = double(float(e[2]));
                tr[i] = double(float((e[0] + e[1]) + e[2]));
                det[i] = double(float((e[0] * e[1]) * e[2]));
            }
            const std::string p = "eig" + std::to_string(d) + "_";
            const std::vector<hsize_t> dims = {hsize_t(n), hsize_t(n)};
            t.f64(p + "lambda1", l1, dims);
            t.f64(p + "lambda2", l2, dims);
            t.f64(p + "lambda3", l3, dims);
            t.f64(p + "trace", tr, dims);
            t.f64(p + "det", det, dims);
            t.f64("delta_slice" + std::to_string(d), slice_values(delta, d), dims);
            t.f64("phi_slice" + std::to_string(d), slice_values(phi, d), dims);
        }
        t.i64("phi_maxima_coords", flat(phi_max), {hsize_t(phi_max.size()), 3});
        t.f64("phi_maxima_values", values_at(phi, phi_max));
        delta.release();
        // the tidal tensor (the Hessian of the potential, per cell) at the catalogue's voids
        if (tidal) {
            const std::vector<Cell>& vc = cr.cat.coords;
            std::vector<double> H;
            if (o.python) {
                Spectrum sp(phi);
                H = hessian_at(sp, vc);
            } else {
                H = matrices(hessian_at_cells(phi, vc));      // the catalogue's own way (voids.cc)
            }
            std::vector<double> tev, tvec;
            eigen_all(H, vc.size(), tev, &tvec);
            t.f64("tidal_eigenvalues", tev, {hsize_t(vc.size()), 3});
            t.f64("tidal_eigenvectors", tvec, {hsize_t(vc.size()), 3, 3});
            t.i64("tidal_coords", flat(vc), {hsize_t(vc.size()), 3});
            t.attr("catalogue", cr.file);
            t.attr("catalogue_voids", int64_t(vc.size()));
            t.attr("catalogue_mtime_ns", file_stamp(cr.file).mtime_ns);
            clock.mark("tidal");
        }
        t.close();
        say("lamina fields: " + std::to_string(minima.size()) + " minima, " + std::to_string(maxima.size()) +
            " maxima, " + std::to_string(saddles.size()) + " saddles, " + std::to_string(phi_max.size()) +
            " potential maxima" + (tidal ? ", the tidal frame at " + std::to_string(cr.cat.size()) + " voids" : "") +
            " -> " + file.generic_string());
        return file.generic_string();
    }
}

void add_fields_options(po::options_description& opts, FieldsRequest& r) {
    opts.add_options()
        ("tidal", po::bool_switch(&r.tidal), "also the tidal tensor's eigenvalues and eigenvectors at the catalogue's voids")
        ("gradient-threshold", po::value(&r.grad_threshold), "a saddle's gradient, as a fraction of the largest (default 0.1)")
        ("force", po::bool_switch(&r.o.force), "build again even when the table matches");
    add_catalogue_options(opts, r.o, r.ov, r.estimator, r.box_mpc);
}

std::string fields_request_problem(const FieldsRequest& r) {
    if (r.path.empty()) return "give the output ('lamina fields --help')";
    if (r.o.smooth_mpc > 0 && r.o.smooth_cells > 0) return "give --smooth-mpc or --smooth-cells, not both";
    if (!(r.grad_threshold > 0)) return "--gradient-threshold must be positive";
    return "";
}

int run_fields(int argc, char** argv) {
    FieldsRequest r;
    int threads = 0;
    po::options_description opts(
        "lamina fields <output> [options]\n\n"
        "The critical points of the smoothed density contrast, its Hessian's eigenvalues, the contrast and the potential on "
        "the three middle slices, the potential's maxima and, with --tidal, the tidal axes at every void. The table is kept "
        "and reused while the grid and the settings are the same.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "this help")
        ("out,o", po::value(&r.out), "the table to write (default: '<output>.fields.h5' next to the grids)")
        ("threads", po::value(&threads), "threads (default: all cores)");
    add_fields_options(opts, r);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&r.path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("fields", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (const std::string why = fields_request_problem(r); !why.empty())
        return say("lamina fields: " + why), 2;
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    try {
        fields_table(r);
        return 0;
    } catch (const std::exception& e) {
        say(std::string("lamina fields: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
