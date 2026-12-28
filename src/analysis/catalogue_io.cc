#include "catalogue_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <stdexcept>
#include <type_traits>
#include "../posix_compat.h"
#include "h5util.h"
#include "util.h"

#include <hdf5.h>

namespace lamina {

namespace {

const VoidSettings kPlain;   // (the rules of a file that does not name its own)
// "-2": by other rules than those (a program from before them would take the file for its own)
std::string format_of(const VoidSettings& s) {
    return s.window_rule == kPlain.window_rule && s.distinct_rule == kPlain.distinct_rule ? "lamina-voids-1" : "lamina-voids-2";
}

template <class T>
hid_t h5type() {
    if constexpr (std::is_same_v<T, double>) return H5T_NATIVE_DOUBLE;
    else if constexpr (std::is_same_v<T, float>) return H5T_NATIVE_FLOAT;
    else if constexpr (std::is_same_v<T, int64_t>) return H5T_NATIVE_INT64;
    else if constexpr (std::is_same_v<T, uint8_t>) return H5T_NATIVE_UINT8;
    else if constexpr (std::is_same_v<T, int8_t>) return H5T_NATIVE_INT8;
    else if constexpr (std::is_same_v<T, int>) return H5T_NATIVE_INT;
    else static_assert(sizeof(T) == 0, "no HDF5 type");
}

void check(herr_t e, const std::string& what) {
    if (e < 0) throw std::runtime_error("HDF5: could not " + what);
}

template <class T>
void write_ds(hid_t loc, const char* name, const T* data, std::vector<hsize_t> dims) {
    if (dims.empty()) dims = {0};
    const hid_t space = H5Screate_simple(int(dims.size()), dims.data(), nullptr);
    const hid_t ds = H5Dcreate2(loc, name, h5type<T>(), space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (ds < 0) throw std::runtime_error(std::string("HDF5: could not create ") + name);
    hsize_t total = 1;
    for (auto d : dims) total *= d;
    if (total) check(H5Dwrite(ds, h5type<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, data), std::string("write ") + name);
    H5Dclose(ds);
    H5Sclose(space);
}

template <class T>
void write_vec(hid_t loc, const char* name, const std::vector<T>& v) {
    write_ds(loc, name, v.data(), {hsize_t(v.size())});
}

template <class T, size_t K>
void write_rows(hid_t loc, const char* name, const std::vector<std::array<T, K>>& v, std::vector<hsize_t> tail) {
    std::vector<T> flat;
    flat.reserve(v.size() * K);
    for (const auto& r : v) flat.insert(flat.end(), r.begin(), r.end());
    std::vector<hsize_t> dims{hsize_t(v.size())};
    dims.insert(dims.end(), tail.begin(), tail.end());
    write_ds(loc, name, flat.data(), dims);
}

template <class T>
void write_attr(hid_t loc, const char* name, const std::vector<T>& v) {
    const hsize_t n = v.size();
    const hid_t space = H5Screate_simple(1, &n, nullptr);
    const hid_t a = H5Acreate2(loc, name, h5type<T>(), space, H5P_DEFAULT, H5P_DEFAULT);
    check(H5Awrite(a, h5type<T>(), v.data()), std::string("write attribute ") + name);
    H5Aclose(a);
    H5Sclose(space);
}

template <class T>
void write_attr(hid_t loc, const char* name, T v) {
    const hid_t space = H5Screate(H5S_SCALAR);
    const hid_t a = H5Acreate2(loc, name, h5type<T>(), space, H5P_DEFAULT, H5P_DEFAULT);
    check(H5Awrite(a, h5type<T>(), &v), std::string("write attribute ") + name);
    H5Aclose(a);
    H5Sclose(space);
}

void write_attr_str(hid_t loc, const char* name, const std::string& s) {
    // variable-length UTF-8: h5py reads it as str
    const hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, H5T_VARIABLE);
    H5Tset_cset(t, H5T_CSET_UTF8);
    const hid_t space = H5Screate(H5S_SCALAR);
    const hid_t a = H5Acreate2(loc, name, t, space, H5P_DEFAULT, H5P_DEFAULT);
    const char* p = s.c_str();
    check(H5Awrite(a, t, &p), std::string("write attribute ") + name);
    H5Aclose(a);
    H5Sclose(space);
    H5Tclose(t);
}

bool has_attr(hid_t loc, const char* name) { return H5Aexists(loc, name) > 0; }

template <class T>
std::vector<T> read_attr_vec(hid_t loc, const char* name) {
    if (!has_attr(loc, name)) throw std::runtime_error(std::string("no attribute ") + name);
    const hid_t a = H5Aopen(loc, name, H5P_DEFAULT);
    const hid_t space = H5Aget_space(a);
    const hssize_t n = H5Sget_simple_extent_npoints(space);
    std::vector<T> v(static_cast<size_t>(n));
    check(H5Aread(a, h5type<T>(), v.data()), std::string("read attribute ") + name);
    H5Sclose(space);
    H5Aclose(a);
    return v;
}

template <class T>
T read_attr(hid_t loc, const char* name) {
    auto v = read_attr_vec<T>(loc, name);
    if (v.size() != 1) throw std::runtime_error(std::string("attribute ") + name + " is not a scalar");
    return v[0];
}

std::string read_attr_str(hid_t loc, const char* name) {
    if (!has_attr(loc, name)) return "";
    const hid_t a = H5Aopen(loc, name, H5P_DEFAULT);
    const hid_t t = H5Aget_type(a);
    std::string s;
    if (H5Tis_variable_str(t) > 0) {
        char* p = nullptr;
        const hid_t mt = H5Tcopy(H5T_C_S1);
        H5Tset_size(mt, H5T_VARIABLE);
        H5Tset_cset(mt, H5Tget_cset(t));
        check(H5Aread(a, mt, &p), std::string("read attribute ") + name);
        if (p) s = p;
        const hid_t space = H5Aget_space(a);
        H5Dvlen_reclaim(mt, space, H5P_DEFAULT, &p);
        H5Sclose(space);
        H5Tclose(mt);
    } else {                                    // a fixed-length string (catalogues from before)
        const size_t n = H5Tget_size(t);
        s.assign(n, '\0');
        const hid_t mt = H5Tcopy(H5T_C_S1);
        H5Tset_size(mt, n);
        check(H5Aread(a, mt, s.data()), std::string("read attribute ") + name);
        H5Tclose(mt);
        s.resize(std::strlen(s.c_str()));
    }
    H5Tclose(t);
    H5Aclose(a);
    return s;
}

template <class T>
std::vector<T> read_ds(hid_t loc, const char* name, std::vector<hsize_t>* dims_out = nullptr) {
    const hid_t ds = H5Dopen2(loc, name, H5P_DEFAULT);
    if (ds < 0) throw std::runtime_error(std::string("no dataset ") + name);
    const hid_t space = H5Dget_space(ds);
    const int rank = H5Sget_simple_extent_ndims(space);
    std::vector<hsize_t> dims(size_t(std::max(rank, 0)));
    H5Sget_simple_extent_dims(space, dims.data(), nullptr);
    hsize_t total = 1;
    for (auto d : dims) total *= d;
    std::vector<T> v(static_cast<size_t>(total));
    if (total) check(H5Dread(ds, h5type<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()), std::string("read ") + name);
    H5Sclose(space);
    H5Dclose(ds);
    if (dims_out) *dims_out = dims;
    return v;
}

template <class T, size_t K>
std::vector<std::array<T, K>> read_rows(hid_t loc, const char* name) {
    const std::vector<T> flat = read_ds<T>(loc, name);
    std::vector<std::array<T, K>> out(flat.size() / K);
    for (size_t i = 0; i < out.size(); i++)
        for (size_t k = 0; k < K; k++) out[i][k] = flat[i * K + k];
    return out;
}

std::vector<double> settings_record(const VoidSettings& s) {
    return {s.sigma_cells, double(s.footprint), s.deep_threshold, s.min_axis_cells, s.max_axis_sigma,
            s.max_axis_box_frac, s.max_axis_ratio, s.rv_step_sigma, s.rv_max_sigma, double(s.rv_dirs),
            double(s.rv_algorithm), s.rv_delta08, double(s.raw), s.raw_step_cells, s.raw_reach_frac,
            double(s.raw_dirs), s.raw_level, double(s.raw_block), double(s.raw_algorithm), double(s.recentre),
            s.rc_smooth_cells, s.rc_search_frac, double(s.rc_iter), double(s.rc_algorithm), double(s.underdense_only)};
}

std::vector<Cell> to_cells(const std::vector<int64_t>& flat) {
    std::vector<Cell> out(flat.size() / 3);
    for (size_t i = 0; i < out.size(); i++) out[i] = {flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]};
    return out;
}

std::vector<int64_t> from_cells(const std::vector<Cell>& c) {
    std::vector<int64_t> flat;
    flat.reserve(c.size() * 3);
    for (const auto& x : c) flat.insert(flat.end(), x.begin(), x.end());
    return flat;
}

struct H5File {
    hid_t id;
    ~H5File() {
        if (id >= 0) H5Fclose(id);
    }
};

struct H5Group {
    hid_t id;
    ~H5Group() {
        if (id >= 0) H5Gclose(id);
    }
};

}  // namespace

void write_catalogue(const std::string& path, const VoidCatalogue& cat, const CatalogueSource& src,
                     const std::vector<Extrema>& extrema) {
    const h5::Gate gate;
    const std::string tmp = path + ".part." + std::to_string(getpid());
    {
        H5File f{H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
        if (f.id < 0) throw std::runtime_error("cannot create " + tmp);
        const hid_t r = f.id;
        const Frame& fr = cat.frame;
        write_attr_str(r, "format", format_of(cat.settings));
        write_attr_str(r, "grid", src.grid_path);
        write_attr(r, "grid_stamp", src.stamp.empty() ? std::vector<int64_t>{0, 0} : src.stamp);
        write_attr(r, "coarsen", src.coarsen);
        write_attr_str(r, "sim", src.sim);
        write_attr_str(r, "snap", src.snap);
        write_attr_str(r, "method", src.method);
        write_attr_str(r, "prefix", src.prefix);
        write_attr(r, "dim", fr.dim);
        write_attr(r, "n_grid", fr.n);
        write_attr(r, "cell_mpc", fr.cell_mpc);
        write_attr(r, "box_mpc", fr.box_mpc());
        write_attr(r, "lo_mpc", std::vector<double>(fr.lo_mpc.begin(), fr.lo_mpc.end()));
        write_attr(r, "periodic", int(fr.periodic));
        write_attr(r, "density_mean", double(cat.density_mean));
        write_attr(r, "settings", settings_record(cat.settings));
        write_attr_str(r, "criterion", cat.settings.criterion);
        write_attr_str(r, "size_rule", cat.settings.size_rule);
        write_attr_str(r, "ridge_rule", cat.settings.ridge_rule);
        write_attr_str(r, "gate_rule", cat.settings.gate_rule);
        write_attr_str(r, "hessian", cat.settings.hessian);
        write_attr_str(r, "smoothing", cat.settings.smoothing);
        if (cat.settings.window_rule != kPlain.window_rule) write_attr_str(r, "window_rule", cat.settings.window_rule);
        if (cat.settings.distinct_rule != kPlain.distinct_rule) write_attr_str(r, "distinct_rule", cat.settings.distinct_rule);
        write_attr(r, "reach_cells", cat.reach_cells);
        write_attr(r, "extrema_searched", int(src.extrema));
        char when[32];
        const std::time_t now = std::time(nullptr);
        std::strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
        write_attr_str(r, "created", when);

        H5Group g{H5Gcreate2(r, "voids", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
        const hsize_t nv = cat.size();
        const std::vector<int64_t> coords = from_cells(cat.coords);
        write_ds(g.id, "coords", coords.data(), {nv, 3});
        write_rows(g.id, "eigenvalues", cat.eigenvalues, {3});
        write_rows(g.id, "eigenvectors", cat.eigenvectors, {3, 3});
        write_rows(g.id, "axis_ratios", cat.axis_ratios, {2});
        write_rows(g.id, "bbks_params", cat.bbks, {2});
        write_vec(g.id, "delta_values", cat.delta_values);
        write_vec(g.id, "deep", cat.deep);
        write_vec(g.id, "well_resolved", cat.well_resolved);
        write_vec(g.id, "edge", cat.edge);
        write_rows(g.id, "semi_axes", cat.semi_axes, {3});
        write_rows(g.id, "orientations", cat.orientations, {3, 3});
        write_vec(g.id, "fit_ellipticity", cat.ellipticity);
        write_vec(g.id, "fit_prolateness", cat.prolateness);
        write_rows(g.id, "positions_mpc", cat.positions_mpc, {3});
        write_vec(g.id, "r_v_cells", cat.r_v_cells);
        write_vec(g.id, "r_v_delta08_cells", cat.r_v_delta08_cells);
        write_vec(g.id, "r_v_ridge_cells", cat.r_v_ridge_cells);
        write_vec(g.id, "r_eff_mpc", cat.r_eff_mpc);
        write_vec(g.id, "distinct", cat.distinct);
        if (cat.settings.distinct_rule == "measured") write_vec(g.id, "r_half_cells", cat.r_half_cells);
        write_vec(g.id, "raw08_measured", cat.raw_measured);
        write_vec(g.id, "raw08_r_cells", cat.raw_r_cells);
        write_vec(g.id, "raw08_never_below", cat.raw_never_below);
        write_vec(g.id, "raw08_capped", cat.raw_capped);
        write_vec(g.id, "raw08_min_enclosed", cat.raw_min_enclosed);
        write_vec(g.id, "raw08rc_r_cells", cat.rc_r_cells);
        write_vec(g.id, "raw08rc_never_below", cat.rc_never_below);
        write_vec(g.id, "raw08rc_capped", cat.rc_capped);
        write_vec(g.id, "raw08rc_min_enclosed", cat.rc_min_enclosed);
        write_vec(g.id, "raw08rc_offset_cells", cat.rc_offset_cells);
        write_vec(g.id, "raw08rc_rule", cat.rc_rule);
        const std::vector<int64_t> rcc = from_cells(cat.rc_coords);
        write_ds(g.id, "raw08rc_coords", rcc.data(), {hsize_t(cat.rc_coords.size()), 3});

        H5Group e{H5Gcreate2(r, "extrema", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
        for (const Extrema& x : extrema) {
            const std::string name = x.field + "_" + x.kind;
            H5Group xg{H5Gcreate2(e.id, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
            const std::vector<int64_t> xc = from_cells(x.coords);
            write_ds(xg.id, "coords", xc.data(), {hsize_t(x.coords.size()), 3});
            write_vec(xg.id, "values", x.values);
            if (!x.radius_cells.empty()) write_vec(xg.id, "radius_cells", x.radius_cells);
        }
    }
    put_in_place(tmp, path);
}

bool read_catalogue(const std::string& path, const VoidSettings& want, const CatalogueSource& want_src,
                    VoidCatalogue& cat, CatalogueSource& src, std::vector<Extrema>& extrema, std::string& why) {
    if (!std::filesystem::exists(path)) {
        why = "no catalogue yet";
        return false;
    }
    const h5::Gate gate;
    H5E_auto2_t old_fn;
    void* old_data;
    H5Eget_auto2(H5E_DEFAULT, &old_fn, &old_data);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    struct Restore {
        H5E_auto2_t f;
        void* d;
        ~Restore() { H5Eset_auto2(H5E_DEFAULT, f, d); }
    } restore{old_fn, old_data};
    try {
        H5File f{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        if (f.id < 0) {
            why = "unreadable";
            return false;
        }
        const hid_t r = f.id;
        const std::string format = read_attr_str(r, "format");
        if (format != format_of(want)) {
            why = format == "lamina-voids-1" || format == "lamina-voids-2" ? "built with other settings" : "another format";
            return false;
        }
        src.grid_path = read_attr_str(r, "grid");
        src.stamp = read_attr_vec<int64_t>(r, "grid_stamp");
        src.coarsen = read_attr<int>(r, "coarsen");
        src.sim = read_attr_str(r, "sim");
        src.snap = read_attr_str(r, "snap");
        src.method = read_attr_str(r, "method");
        src.prefix = read_attr_str(r, "prefix");
        if (!want_src.stamp.empty() && src.stamp != want_src.stamp) {
            why = "built from another version of the grid";
            return false;
        }
        if (want_src.coarsen != src.coarsen) {
            why = "built on another block average";
            return false;
        }
        const std::vector<double> rec = read_attr_vec<double>(r, "settings");
        std::string smoothing = read_attr_str(r, "smoothing");
        if (smoothing.empty()) smoothing = "real";   // (a catalogue from before the Fourier smoothing)
        const auto rule = [&](const char* name, const std::string& plain) { return has_attr(r, name) ? read_attr_str(r, name) : plain; };
        if (rec != settings_record(want) || smoothing != want.smoothing || read_attr_str(r, "criterion") != want.criterion ||
            read_attr_str(r, "size_rule") != want.size_rule || read_attr_str(r, "ridge_rule") != want.ridge_rule ||
            read_attr_str(r, "gate_rule") != want.gate_rule || read_attr_str(r, "hessian") != want.hessian ||
            rule("window_rule", kPlain.window_rule) != want.window_rule || rule("distinct_rule", kPlain.distinct_rule) != want.distinct_rule) {
            why = "built with other settings";
            return false;
        }
        Frame& fr = cat.frame;
        fr.dim = read_attr<int>(r, "dim");
        fr.n = read_attr<int64_t>(r, "n_grid");
        fr.cell_mpc = read_attr<double>(r, "cell_mpc");
        const auto lo = read_attr_vec<double>(r, "lo_mpc");
        for (size_t a = 0; a < 3 && a < lo.size(); a++) fr.lo_mpc[a] = lo[a];
        fr.periodic = read_attr<int>(r, "periodic") != 0;
        hsize_t count = 0;
        H5Group e{H5Gopen2(r, "extrema", H5P_DEFAULT)};
        H5Gget_num_objs(e.id, &count);
        // (a file without the mark: a periodic 3D box's has at least the potential's maxima when they were looked for)
        src.extrema = has_attr(r, "extrema_searched") ? read_attr<int>(r, "extrema_searched") != 0
                                                      : count > 0 || !fr.periodic || fr.dim != 3;
        if (want_src.extrema && !src.extrema) {
            why = "built without the fields' extrema";
            return false;
        }
        cat.settings = want;
        if (want_src.frame) {     // the grid may have had no box, or another --box-mpc, when the catalogue was built
            const double box = want_src.frame->box_mpc();
            double off = std::fabs(fr.box_mpc() - box);
            for (int a = 0; a < fr.dim; a++) off = std::max(off, std::fabs(fr.lo_mpc[size_t(a)] - want_src.frame->lo_mpc[size_t(a)]));
            if (off > 1e-3 * box) {
                why = "built for another box (" + fmt_g(fr.box_mpc()) + " Mpc)";
                return false;
            }
        }
        cat.density_mean = float(read_attr<double>(r, "density_mean"));
        cat.reach_cells = read_attr<double>(r, "reach_cells");

        H5Group g{H5Gopen2(r, "voids", H5P_DEFAULT)};
        cat.coords = to_cells(read_ds<int64_t>(g.id, "coords"));
        cat.eigenvalues = read_rows<double, 3>(g.id, "eigenvalues");
        cat.eigenvectors = read_rows<double, 9>(g.id, "eigenvectors");
        cat.axis_ratios = read_rows<double, 2>(g.id, "axis_ratios");
        cat.bbks = read_rows<double, 2>(g.id, "bbks_params");
        cat.delta_values = read_ds<float>(g.id, "delta_values");
        cat.deep = read_ds<uint8_t>(g.id, "deep");
        cat.well_resolved = read_ds<uint8_t>(g.id, "well_resolved");
        cat.edge = read_ds<uint8_t>(g.id, "edge");
        cat.semi_axes = read_rows<float, 3>(g.id, "semi_axes");
        cat.orientations = read_rows<float, 9>(g.id, "orientations");
        cat.ellipticity = read_ds<float>(g.id, "fit_ellipticity");
        cat.prolateness = read_ds<float>(g.id, "fit_prolateness");
        cat.positions_mpc = read_rows<float, 3>(g.id, "positions_mpc");
        cat.r_v_cells = read_ds<double>(g.id, "r_v_cells");
        cat.r_v_delta08_cells = read_ds<double>(g.id, "r_v_delta08_cells");
        cat.r_v_ridge_cells = read_ds<double>(g.id, "r_v_ridge_cells");
        cat.r_eff_mpc = read_ds<float>(g.id, "r_eff_mpc");
        cat.distinct = read_ds<uint8_t>(g.id, "distinct");
        cat.r_half_cells.clear();
        if (want.distinct_rule == "measured") cat.r_half_cells = read_ds<double>(g.id, "r_half_cells");
        cat.raw_measured = read_ds<uint8_t>(g.id, "raw08_measured");
        cat.raw_r_cells = read_ds<double>(g.id, "raw08_r_cells");
        cat.raw_never_below = read_ds<uint8_t>(g.id, "raw08_never_below");
        cat.raw_capped = read_ds<uint8_t>(g.id, "raw08_capped");
        cat.raw_min_enclosed = read_ds<double>(g.id, "raw08_min_enclosed");
        cat.rc_r_cells = read_ds<double>(g.id, "raw08rc_r_cells");
        cat.rc_never_below = read_ds<uint8_t>(g.id, "raw08rc_never_below");
        cat.rc_capped = read_ds<uint8_t>(g.id, "raw08rc_capped");
        cat.rc_min_enclosed = read_ds<double>(g.id, "raw08rc_min_enclosed");
        cat.rc_offset_cells = read_ds<double>(g.id, "raw08rc_offset_cells");
        cat.rc_rule = read_ds<int8_t>(g.id, "raw08rc_rule");
        cat.rc_coords = to_cells(read_ds<int64_t>(g.id, "raw08rc_coords"));

        extrema.clear();
        for (hsize_t i = 0; i < count; i++) {
            char name[256];
            H5Gget_objname_by_idx(e.id, i, name, sizeof name);
            H5Group xg{H5Gopen2(e.id, name, H5P_DEFAULT)};
            Extrema x;
            const std::string nm = name;
            const size_t us = nm.rfind('_');
            x.field = nm.substr(0, us);
            x.kind = us == std::string::npos ? "" : nm.substr(us + 1);
            x.coords = to_cells(read_ds<int64_t>(xg.id, "coords"));
            x.values = read_ds<float>(xg.id, "values");
            if (H5Lexists(xg.id, "radius_cells", H5P_DEFAULT) > 0) x.radius_cells = read_ds<float>(xg.id, "radius_cells");
            extrema.push_back(std::move(x));
        }
    } catch (const std::exception& ex) {
        why = std::string("unreadable (") + ex.what() + ")";
        return false;
    }
    return true;
}

namespace {

void num(std::string& o, double v, int digits = 10) {
    if (!std::isfinite(v)) {
        o += "null";
        return;
    }
    char b[40];
    std::snprintf(b, sizeof b, "%.*g", digits, v);
    o += b;
}

template <class V>
void list(std::string& o, const V& v, int digits = 10) {
    o += '[';
    for (size_t i = 0; i < v.size(); i++) {
        if (i) o += ',';
        num(o, double(v[i]), digits);
    }
    o += ']';
}

void bools(std::string& o, const std::vector<uint8_t>& v) {
    o += '[';
    for (size_t i = 0; i < v.size(); i++) {
        if (i) o += ',';
        o += v[i] ? "true" : "false";
    }
    o += ']';
}

void str(std::string& o, const std::string& s) {
    o += '"';
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (static_cast<unsigned char>(c) < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
            continue;
        }
        o += c;
    }
    o += '"';
}

void key(std::string& o, const char* k) {
    if (o.back() != '{') o += ',';
    str(o, k);
    o += ':';
}

std::string g_format(double v) {
    char b[40];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}

}  // namespace

std::string outlines_json(const VoidCatalogue& cat, const CatalogueSource& src, const std::vector<Extrema>& extrema,
                          double sigma_asked_mpc) {
    const Frame& fr = cat.frame;
    const VoidSettings& s = cat.settings;
    const double cell = fr.cell_mpc;
    const size_t nv = cat.size();
    const int dim = fr.dim;
    std::string o = "{";
    key(o, "coarsened");
    o += std::to_string(src.coarsen);
    key(o, "sim");
    str(o, src.sim);
    key(o, "snap");
    o += src.snap.empty() ? "null" : std::to_string(std::stoi(src.snap));
    key(o, "prefix");
    str(o, src.prefix);
    key(o, "method");
    str(o, src.method);
    key(o, "dim");
    o += std::to_string(dim);
    key(o, "periodic");
    o += fr.periodic ? "true" : "false";
    key(o, "box_mpc");
    num(o, fr.box_mpc(), 17);
    key(o, "lo_mpc");
    list(o, std::vector<double>(fr.lo_mpc.begin(), fr.lo_mpc.end()), 17);
    key(o, "cell_mpc");
    num(o, cell, 17);
    key(o, "n_grid");
    o += std::to_string(fr.n);
    key(o, "sigma_mpc");
    num(o, std::max(s.sigma_cells, 1.0) * cell, 17);
    key(o, "footprint");
    o += std::to_string(s.footprint);
    key(o, "namespace");
    str(o, "r" + std::to_string(fr.n) + "_s" + g_format(s.sigma_cells) + "_f" + std::to_string(s.footprint) + "_" +
               s.criterion + "_g0.1_" + (python_rules(s) ? "v2" : "v3"));
    key(o, "rules");
    str(o, python_rules(s) ? "python" : "lamina");
    key(o, "size_rule");
    str(o, s.size_rule);
    key(o, "ridge_rule");
    str(o, s.ridge_rule);
    key(o, "gate_rule");
    str(o, s.gate_rule);
    key(o, "hessian");
    str(o, s.hessian);
    if (s.smoothing != "real") {
        key(o, "smoothing");
        str(o, s.smoothing);
    }
    if (s.window_rule != kPlain.window_rule) {
        key(o, "window_rule");
        str(o, s.window_rule);
    }
    if (s.distinct_rule != kPlain.distinct_rule) {
        key(o, "distinct_rule");
        str(o, s.distinct_rule);
    }
    key(o, "centres_mpc");
    o += '[';
    for (size_t i = 0; i < nv; i++) {
        if (i) o += ',';
        std::vector<double> c(size_t(dim == 3 ? 3 : 2));
        for (int a = 0; a < dim; a++) c[size_t(a)] = fr.lo_mpc[size_t(a)] + (double(cat.coords[i][size_t(a)]) + 0.5) * cell;
        list(o, c);
    }
    o += ']';
    std::vector<double> rv(nv), r8(nv), rr(nv), reff(nv), delta(nv), raw(nv), rawrc(nv);
    for (size_t i = 0; i < nv; i++) {
        rv[i] = cat.r_v_cells[i] * cell;
        r8[i] = cat.r_v_delta08_cells[i] * cell;
        rr[i] = cat.r_v_ridge_cells[i] * cell;
        reff[i] = double(cat.r_eff_mpc[i]);
        delta[i] = double(cat.delta_values[i]);
        raw[i] = cat.raw_r_cells.empty() ? NAN : cat.raw_r_cells[i] * cell;
        rawrc[i] = cat.rc_r_cells.empty() ? NAN : cat.rc_r_cells[i] * cell;
    }
    key(o, "r_v_mpc");
    list(o, rv);
    key(o, "r_eff_mpc");
    list(o, reff);
    key(o, "resolved");
    bools(o, cat.well_resolved);
    key(o, "distinct");
    bools(o, cat.distinct);
    key(o, "deep");
    bools(o, cat.deep);
    key(o, "edge");
    bools(o, cat.edge);
    key(o, "delta");
    list(o, delta);
    key(o, "sigma_asked_mpc");
    num(o, sigma_asked_mpc, 17);
    key(o, "r_v_defs");
    o += '{';
    key(o, "crossing");
    list(o, rv);
    key(o, "delta08");
    list(o, r8);
    key(o, "ridge");
    list(o, rr);
    o += '}';
    key(o, "raw08_mpc");
    list(o, raw);
    key(o, "raw08rc_mpc");
    list(o, rawrc);
    key(o, "semi_axes_mpc");
    o += '[';
    for (size_t i = 0; i < nv; i++) {
        if (i) o += ',';
        if (!cat.well_resolved[i]) {
            o += "null";
            continue;
        }
        list(o, std::vector<double>(cat.semi_axes[i].begin(), cat.semi_axes[i].begin() + dim));
    }
    o += ']';
    // each minimum's Hessian, ordered by |lambda| ascending: eigenvalues signed, unit eigenvectors as rows
    key(o, "ellipsoid_axes");
    std::string ev_out = "[";
    o += '[';
    for (size_t i = 0; i < nv; i++) {
        if (i) {
            o += ',';
            ev_out += ',';
        }
        const auto& e = cat.eigenvalues[i];
        int order[3] = {0, 1, 2};
        double ab[3];
        bool finite = true;
        for (int a = 0; a < dim; a++) {
            ab[a] = std::fabs(e[size_t(a)]) + 1e-12;
            finite = finite && std::isfinite(e[size_t(a)]);
        }
        if (!finite) {
            o += "null";
            ev_out += "null";
            continue;
        }
        std::stable_sort(order, order + dim, [&](int x, int y) { return ab[x] < ab[y]; });
        o += '[';
        for (int a = 0; a < dim; a++) {
            if (a) o += ',';
            std::vector<double> row(static_cast<size_t>(dim));
            for (int r = 0; r < dim; r++) row[size_t(r)] = cat.eigenvectors[i][size_t(r * 3 + order[a])];
            list(o, row, 8);
        }
        o += ']';
        std::vector<double> ev(static_cast<size_t>(dim));
        for (int a = 0; a < dim; a++) ev[size_t(a)] = e[size_t(order[a])];
        list(ev_out, ev, 17);
    }
    o += ']';
    ev_out += ']';
    key(o, "eigenvalues_cells");
    o += ev_out;
    key(o, "extrema");
    o += '{';
    for (const Extrema& x : extrema) {
        key(o, (x.field + "_" + x.kind).c_str());
        o += '{';
        key(o, "centres_mpc");
        o += '[';
        for (size_t i = 0; i < x.coords.size(); i++) {
            if (i) o += ',';
            std::vector<double> c(size_t(dim == 3 ? 3 : 2));
            for (int a = 0; a < dim; a++) c[size_t(a)] = fr.lo_mpc[size_t(a)] + (double(x.coords[i][size_t(a)]) + 0.5) * cell;
            list(o, c);
        }
        o += ']';
        key(o, "values");
        list(o, x.values);
        if (!x.radius_cells.empty()) {
            std::vector<double> r(x.radius_cells.size());
            for (size_t i = 0; i < r.size(); i++) r[i] = double(x.radius_cells[i]) * cell;
            key(o, "radius_mpc");
            list(o, r);
        }
        o += '}';
    }
    o += '}';
    o += '}';
    return o;
}

}  // namespace lamina
