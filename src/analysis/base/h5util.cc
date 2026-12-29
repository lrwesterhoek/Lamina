#include "h5util.h"

#include "../../gadget_binary.h"
#include "../../h5_rows.h"

#include <atomic>
#include <cctype>
#include <cmath>

#include "../../hdf5_filters.h"
#include "util.h"

namespace lamina::h5 {

namespace {

herr_t walk_cb(unsigned, const H5E_error2_t* err, void* data) {
    auto* out = static_cast<std::vector<std::string>*>(data);
    out->push_back(err && err->desc ? err->desc : "");
    return 0;
}

// a failed read or write in the system's words, without the time, the descriptor and the buffer HDF5 adds
std::string plain(const std::string& why) {
    static const std::string kSaid = "error message = '";
    const size_t at = why.find(kSaid), end = at == std::string::npos ? at : why.find('\'', at + kSaid.size());
    if (end == std::string::npos || (why.rfind("file write failed", 0) != 0 && why.rfind("file read failed", 0) != 0)) return why;
    return why.substr(at + kSaid.size(), end - at - kSaid.size());
}

std::atomic<bool> g_file_lost{false};

void fail(const std::string& what) { throw Error(what + ": " + error_text()); }

hid_t check(hid_t id, const std::string& what) {
    if (id < 0) fail(what);
    return id;
}

void check(herr_t rc, const char* what, const std::string& name) {
    if (rc < 0) fail(std::string(what) + " " + name);
}

// a failed read of a dataset compressed with a filter this build lacks says which one and what to install
[[noreturn]] void fail_read(hid_t dset) {
    const std::string why = error_text(), missing = hdf5filters::missing(dset);
    throw Error("Can't read data: " + (missing.empty() ? why : missing));
}

}  // namespace

std::string error_text() {
    const Gate gate;
    std::vector<std::string> descs;   // innermost first
    H5Ewalk2(H5E_DEFAULT, H5E_WALK_UPWARD, walk_cb, &descs);
    H5Eclear2(H5E_DEFAULT);
    if (descs.empty()) return "unknown HDF5 error";
    std::string top = descs.back();
    if (!top.empty()) top[0] = char(std::toupper(static_cast<unsigned char>(top[0])));
    if (descs.size() == 1) return top;
    return top + " (" + plain(descs.front()) + ")";
}

void quiet() {
    const Gate gate;
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
}

void Id::reset() {
    const Gate gate;
    if (id_ >= 0) close();
}

bool Id::close() {
    const Gate gate;
    if (id_ < 0) return true;
    herr_t rc;
    switch (H5Iget_type(id_)) {
        case H5I_FILE:
            rc = H5Fclose(id_);
            if (rc < 0) g_file_lost = true;
            break;
        case H5I_GROUP: rc = H5Gclose(id_); break;
        case H5I_DATASET: rc = H5Dclose(id_); break;
        case H5I_DATATYPE: rc = H5Tclose(id_); break;
        case H5I_DATASPACE: rc = H5Sclose(id_); break;
        case H5I_ATTR: rc = H5Aclose(id_); break;
        case H5I_GENPROP_LST: rc = H5Pclose(id_); break;
        default: rc = H5Idec_ref(id_) < 0 ? -1 : 0; break;
    }
    id_ = -1;
    return rc >= 0;
}

bool Id::file_lost() { return g_file_lost; }

Id open_file(const std::string& path, unsigned flags) {
    const Gate gate;
    hdf5filters::enable();
    const hid_t f = H5Fopen(path.c_str(), flags, H5P_DEFAULT);
    if (f < 0) throw Error(error_text());   // "Unable to open file (truncated file: ...)", as h5py words it
    return Id(f);
}

Id create_file(const std::string& path, bool exclusive) {
    const Gate gate;
    Id fcpl(check(H5Pcreate(H5P_FILE_CREATE), "Unable to make a property list"));
    H5Pset_obj_track_times(fcpl, 0);   // the root group holds no creation time: the same run gives the same bytes
    return Id(check(H5Fcreate(path.c_str(), exclusive ? H5F_ACC_EXCL : H5F_ACC_TRUNC, fcpl, H5P_DEFAULT),
                    "Unable to create file " + path));
}

bool exists(hid_t loc, const std::string& path) {
    const Gate gate;
    // each component in turn, as h5py's 'name in group' (a dangling link is not there)
    std::string sofar;
    size_t i = 0;
    while (i <= path.size()) {
        size_t j = path.find('/', i);
        if (j == std::string::npos) j = path.size();
        sofar += (sofar.empty() ? "" : "/") + path.substr(i, j - i);
        if (H5Lexists(loc, sofar.c_str(), H5P_DEFAULT) <= 0) {
            H5Eclear2(H5E_DEFAULT);
            return false;
        }
        i = j + 1;
    }
    const htri_t o = H5Oexists_by_name(loc, path.c_str(), H5P_DEFAULT);
    H5Eclear2(H5E_DEFAULT);
    return o > 0;
}

static H5I_type_t kind_of(hid_t loc, const std::string& name) {
    const Gate gate;
    if (!exists(loc, name)) return H5I_BADID;
    const hid_t o = H5Oopen(loc, name.c_str(), H5P_DEFAULT);
    if (o < 0) {
        H5Eclear2(H5E_DEFAULT);
        return H5I_BADID;
    }
    const H5I_type_t t = H5Iget_type(o);
    H5Oclose(o);
    return t;
}

bool is_dataset(hid_t loc, const std::string& name) {
    const Gate gate;
    return kind_of(loc, name) == H5I_DATASET;
}
bool is_group(hid_t loc, const std::string& name) {
    const Gate gate;
    return kind_of(loc, name) == H5I_GROUP;
}

Id open_group(hid_t loc, const std::string& name) {
    const Gate gate;
    return Id(check(H5Gopen2(loc, name.c_str(), H5P_DEFAULT), "Unable to open group " + name));
}
Id open_dataset(hid_t loc, const std::string& name) {
    const Gate gate;
    return Id(check(H5Dopen2(loc, name.c_str(), H5P_DEFAULT), "Unable to open dataset " + name));
}
Id create_group(hid_t loc, const std::string& name) {
    const Gate gate;
    return Id(check(H5Gcreate2(loc, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                    "Unable to create group " + name));
}
Id require_group(hid_t loc, const std::string& name) {
    const Gate gate;
    return is_group(loc, name) ? open_group(loc, name) : create_group(loc, name);
}

static herr_t member_cb(hid_t, const char* name, const H5L_info_t*, void* data) {
    static_cast<std::vector<std::string>*>(data)->push_back(name);
    return 0;
}

std::vector<std::string> members(hid_t group) {
    const Gate gate;
    std::vector<std::string> out;
    hsize_t idx = 0;
    if (H5Literate(group, H5_INDEX_NAME, H5_ITER_INC, &idx, member_cb, &out) < 0) fail("Unable to list a group");
    return out;
}

void copy_object(hid_t src, const std::string& name, hid_t dst, const std::string& dst_name) {
    const Gate gate;
    check(H5Ocopy(src, name.c_str(), dst, dst_name.c_str(), H5P_DEFAULT, H5P_DEFAULT), "Unable to copy", name);
}

hsize_t Shape::row_elems() const {
    hsize_t n = 1;
    for (size_t i = 1; i < dims.size(); i++) n *= dims[i];
    return n;
}

Shape shape_of(hid_t dset) {
    const Gate gate;
    Id sp(check(H5Dget_space(dset), "Unable to get a dataspace"));
    const int nd = H5Sget_simple_extent_ndims(sp);
    if (nd < 0) fail("Unable to read a dataset's shape");
    Shape s;
    s.dims.resize(size_t(nd));
    if (nd > 0) H5Sget_simple_extent_dims(sp, s.dims.data(), nullptr);
    return s;
}

Id type_of(hid_t dset) {
    const Gate gate;
    return Id(check(H5Dget_type(dset), "Unable to get a dataset's type"));
}
bool same_type(hid_t a, hid_t b) {
    const Gate gate;
    return H5Tequal(a, b) > 0;
}
bool is_float(hid_t type) {
    const Gate gate;
    return H5Tget_class(type) == H5T_FLOAT;
}
bool is_integer(hid_t type) {
    const Gate gate;
    return H5Tget_class(type) == H5T_INTEGER;
}
size_t type_size(hid_t type) {
    const Gate gate;
    return H5Tget_size(type);
}

Id create_dataset(hid_t loc, const std::string& name, hid_t type, const std::vector<hsize_t>& dims) {
    const Gate gate;
    Id sp(check(dims.empty() ? H5Screate(H5S_SCALAR) : H5Screate_simple(int(dims.size()), dims.data(), nullptr),
                "Unable to make a dataspace"));
    Id dcpl(check(H5Pcreate(H5P_DATASET_CREATE), "Unable to make a property list"));
    H5Pset_obj_track_times(dcpl, 0);   // as h5py: no creation time in the file
    return Id(check(H5Dcreate2(loc, name.c_str(), type, sp, H5P_DEFAULT, dcpl, H5P_DEFAULT),
                    "Unable to create dataset " + name));
}

static void rows_io(hid_t dset, hsize_t lo, hsize_t n, hid_t memtype, void* rbuf, const void* wbuf) {
    const Gate gate;
    const Shape s = shape_of(dset);
    if (s.scalar()) {
        const herr_t rc = rbuf ? H5Dread(dset, memtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, rbuf)
                               : H5Dwrite(dset, memtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, wbuf);
        if (rc < 0) rbuf ? fail_read(dset) : fail("Can't write data");
        return;
    }
    if (n == 0) return;
    Id fsp(check(H5Dget_space(dset), "Unable to get a dataspace"));
    std::vector<hsize_t> start(s.dims.size(), 0), count = s.dims;
    start[0] = lo;
    count[0] = n;
    if (H5Sselect_hyperslab(fsp, H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr) < 0)
        fail("Unable to select rows");
    Id msp(check(H5Screate_simple(int(count.size()), count.data(), nullptr), "Unable to make a dataspace"));
    const herr_t rc = rbuf ? H5Dread(dset, memtype, msp, fsp, H5P_DEFAULT, rbuf)
                           : H5Dwrite(dset, memtype, msp, fsp, H5P_DEFAULT, wbuf);
    if (rc < 0) rbuf ? fail_read(dset) : fail("Can't write data");
}

void read_rows(hid_t dset, hsize_t lo, hsize_t n, hid_t memtype, void* buf) {
    const Gate gate;
    // compressed chunks (a compact snapshot, h5_rows.h): inflated by every thread; HDF5 does it on one
    if (n >= 65536 && h5rows::compressed(dset)) {
        if (!h5rows::read(dset, lo, n, memtype, buf)) fail("Can't read data");
        return;
    }
    rows_io(dset, lo, n, memtype, buf, nullptr);
}

void read_row_list(hid_t dset, const std::vector<hsize_t>& rows, hid_t memtype, void* buf) {
    const Gate gate;
    if (rows.empty()) return;
    const Shape s = shape_of(dset);
    if (s.scalar() || s.dims.size() > 2) fail("read_row_list: a 1D or 2D dataset only");
    const hsize_t cols = s.dims.size() == 2 ? s.dims[1] : 1, rank = hsize_t(s.dims.size());
    std::vector<hsize_t> coords;
    coords.reserve(size_t(rows.size() * cols * rank));
    for (const hsize_t r : rows) {
        if (r >= s.dims[0]) fail("read_row_list: row " + std::to_string(r) + " past the dataset's end");
        for (hsize_t j = 0; j < cols; j++) {
            coords.push_back(r);
            if (rank == 2) coords.push_back(j);
        }
    }
    const hsize_t npts = hsize_t(rows.size()) * cols;
    Id fsp(check(H5Dget_space(dset), "Unable to get a dataspace"));
    if (H5Sselect_elements(fsp, H5S_SELECT_SET, size_t(npts), coords.data()) < 0) fail("Unable to select rows");
    Id msp(check(H5Screate_simple(1, &npts, nullptr), "Unable to make a dataspace"));
    if (H5Dread(dset, memtype, msp, fsp, H5P_DEFAULT, buf) < 0) fail_read(dset);
}
void write_rows(hid_t dset, hsize_t lo, hsize_t n, hid_t memtype, const void* buf) {
    const Gate gate;
    rows_io(dset, lo, n, memtype, nullptr, buf);
}

bool has_attr(hid_t obj, const std::string& name) {
    const Gate gate;
    const htri_t r = H5Aexists(obj, name.c_str());
    if (r < 0) H5Eclear2(H5E_DEFAULT);
    return r > 0;
}

static herr_t attr_cb(hid_t, const char* name, const H5A_info_t*, void* data) {
    static_cast<std::vector<std::string>*>(data)->push_back(name);
    return 0;
}

std::vector<std::string> attr_names(hid_t obj) {
    const Gate gate;
    std::vector<std::string> out;
    hsize_t idx = 0;
    if (H5Aiterate2(obj, H5_INDEX_NAME, H5_ITER_INC, &idx, attr_cb, &out) < 0) fail("Unable to list attributes");
    return out;
}

static size_t attr_count(hid_t a, std::vector<hsize_t>* dims_out) {
    const Gate gate;
    Id sp(check(H5Aget_space(a), "Unable to get an attribute's dataspace"));
    const int nd = H5Sget_simple_extent_ndims(sp);
    std::vector<hsize_t> dims(size_t(std::max(nd, 0)));
    if (nd > 0) H5Sget_simple_extent_dims(sp, dims.data(), nullptr);
    if (dims_out) *dims_out = dims;
    return size_t(H5Sget_simple_extent_npoints(sp));
}

std::vector<double> attr_doubles(hid_t obj, const std::string& name) {
    const Gate gate;
    Id a(check(H5Aopen(obj, name.c_str(), H5P_DEFAULT), "Unable to open attribute " + name));
    std::vector<double> v(attr_count(a, nullptr));
    if (!v.empty() && H5Aread(a, H5T_NATIVE_DOUBLE, v.data()) < 0) fail("Unable to read attribute " + name);
    return v;
}

std::vector<int64_t> attr_ints(hid_t obj, const std::string& name) {
    const Gate gate;
    Id a(check(H5Aopen(obj, name.c_str(), H5P_DEFAULT), "Unable to open attribute " + name));
    std::vector<int64_t> v(attr_count(a, nullptr));
    if (!v.empty() && H5Aread(a, H5T_NATIVE_INT64, v.data()) < 0) fail("Unable to read attribute " + name);
    return v;
}

std::vector<hsize_t> attr_dims(hid_t obj, const std::string& name) {
    const Gate gate;
    Id a(check(H5Aopen(obj, name.c_str(), H5P_DEFAULT), "Unable to open attribute " + name));
    std::vector<hsize_t> d;
    attr_count(a, &d);
    return d;
}

bool attr_is_float(hid_t obj, const std::string& name) {
    const Gate gate;
    Id a(check(H5Aopen(obj, name.c_str(), H5P_DEFAULT), "Unable to open attribute " + name));
    Id t(check(H5Aget_type(a), "Unable to get an attribute's type"));
    return H5Tget_class(t) == H5T_FLOAT;
}

static void set_attr(hid_t obj, const std::string& name, hid_t type, const void* data,
                     const std::vector<hsize_t>& dims) {
    const Gate gate;
    if (has_attr(obj, name) && H5Adelete(obj, name.c_str()) < 0) fail("Unable to replace attribute " + name);
    Id sp(check(dims.empty() ? H5Screate(H5S_SCALAR) : H5Screate_simple(int(dims.size()), dims.data(), nullptr),
                "Unable to make a dataspace"));
    Id a(check(H5Acreate2(obj, name.c_str(), type, sp, H5P_DEFAULT, H5P_DEFAULT), "Unable to create attribute " + name));
    if (H5Awrite(a, type, data) < 0) fail("Unable to write attribute " + name);
}

void set_attr_f64(hid_t obj, const std::string& name, const std::vector<double>& v, const std::vector<hsize_t>& dims) {
    const Gate gate;
    set_attr(obj, name, H5T_NATIVE_DOUBLE, v.data(), dims);
}
void set_attr_f64(hid_t obj, const std::string& name, double v) {
    const Gate gate;
    set_attr(obj, name, H5T_NATIVE_DOUBLE, &v, {});
}
void set_attr_i64(hid_t obj, const std::string& name, const std::vector<int64_t>& v, const std::vector<hsize_t>& dims) {
    const Gate gate;
    set_attr(obj, name, H5T_NATIVE_INT64, v.data(), dims);
}
void set_attr_i64(hid_t obj, const std::string& name, int64_t v) {
    const Gate gate;
    set_attr(obj, name, H5T_NATIVE_INT64, &v, {});
}
void set_attr_u32(hid_t obj, const std::string& name, const std::vector<uint32_t>& v, const std::vector<hsize_t>& dims) {
    const Gate gate;
    set_attr(obj, name, H5T_NATIVE_UINT32, v.data(), dims);
}

void copy_attr(hid_t src, const std::string& name, hid_t dst) {
    const Gate gate;
    Id a(check(H5Aopen(src, name.c_str(), H5P_DEFAULT), "Unable to open attribute " + name));
    Id t(check(H5Aget_type(a), "Unable to get an attribute's type"));
    Id sp(check(H5Aget_space(a), "Unable to get an attribute's dataspace"));
    const size_t n = size_t(H5Sget_simple_extent_npoints(sp));
    std::vector<unsigned char> buf(std::max<size_t>(1, n) * H5Tget_size(t));
    if (n && H5Aread(a, t, buf.data()) < 0) fail("Unable to read attribute " + name);
    if (has_attr(dst, name) && H5Adelete(dst, name.c_str()) < 0) fail("Unable to replace attribute " + name);
    Id b(check(H5Acreate2(dst, name.c_str(), t, sp, H5P_DEFAULT, H5P_DEFAULT), "Unable to create attribute " + name));
    const bool ok = !n || H5Awrite(b, t, buf.data()) >= 0;
    const bool vlen = H5Tdetect_class(t, H5T_VLEN) > 0 || (H5Tget_class(t) == H5T_STRING && H5Tis_variable_str(t) > 0);
    if (vlen && n) {
#if H5_VERSION_GE(1, 12, 0)
        H5Treclaim(t, sp, H5P_DEFAULT, buf.data());
#else
        H5Dvlen_reclaim(t, sp, H5P_DEFAULT, buf.data());
#endif
    }
    if (!ok) fail("Unable to write attribute " + name);
}

void copy_attrs(hid_t src, hid_t dst) {
    const Gate gate;
    for (const auto& n : attr_names(src)) copy_attr(src, n, dst);
}

namespace {
constexpr std::pair<const char*, const char*> kCosmology[] = {       // Gadget's name, SWIFT's
    {"HubbleParam", "h"}, {"Omega0", "Omega_m"}, {"OmegaLambda", "Omega_lambda"}, {"OmegaBaryon", "Omega_b"}, {"DarkEnergyW0", "w_0"}, {"DarkEnergyWa", "w_a"}};

std::optional<double> first_value(hid_t file, const char* group, const std::string& name) {
    const Gate gate;
    try {
        if (!is_group(file, group)) return std::nullopt;
        const Id g = open_group(file, group);
        if (!has_attr(g, name)) return std::nullopt;
        const auto v = attr_doubles(g, name);
        const bool cube = name != "BoxSize" || std::all_of(v.begin(), v.end(), [&](double side) { return std::abs(side - v[0]) <= 1e-10 * std::abs(v[0]); });
        if (!v.empty() && cube) return v[0];
    } catch (const std::exception&) {
        H5Eclear2(H5E_DEFAULT);
    }
    return std::nullopt;
}
}  // namespace

bool cosmology_name(const std::string& name) {
    return std::any_of(std::begin(kCosmology), std::end(kCosmology), [&](const auto& k) { return name == k.first; });
}

bool is_swift(hid_t file) {
    const Gate gate;
    return is_group(file, "Cosmology") && first_value(file, "Header", "Scale-factor");
}

std::optional<double> header_value(hid_t file, const std::string& name) {
    return first_value(file, "Header", name == "Time" && is_swift(file) ? "Scale-factor" : name);
}

std::optional<double> beside_header(hid_t file, const std::string& name) {
    for (const auto& [gadget, swift] : kCosmology) {
        if (name != gadget) continue;
        const auto v = first_value(file, "Parameters", name);
        return v ? v : first_value(file, "Cosmology", swift);
    }
    return std::nullopt;
}

std::optional<double> snapshot_value(hid_t file, const std::string& name) {
    const auto v = header_value(file, name);
    return v ? v : beside_header(file, name);
}

std::optional<double> binary_header_value(const std::string& path, const std::string& name) {
    const auto h = gadgetbin::header_of(path);
    if (!h) return std::nullopt;
    for (const auto& [known, value] : {std::pair{"Time", h->time}, {"Redshift", h->redshift}, {"BoxSize", h->box},
                                       {"HubbleParam", h->hubble}, {"Omega0", h->omega0}, {"OmegaLambda", h->omega_lambda}})
        if (name == known) return value;
    return std::nullopt;
}

Id open_now(const std::string& path) {
    quiet();
    try {
        return open_file(path);
    } catch (const std::exception&) {
        throw Unread{};
    }
}

std::optional<double> file_header_value(const std::string& path, const std::string& name) {
    // (a rule that changes has a new tag: what was remembered under the old one is not used)
    return remembered_value(path, (name == "BoxSize" ? "header-cube:" : "header-first2:") + name, [=] {
        const auto binary = binary_header_value(path, name);
        return binary ? binary : header_value(open_now(path), name);
    });
}

// (the header's under a tag of its own, asked first, which most files have it all in)
std::optional<double> file_value(const std::string& path, const std::string& name) {
    const auto v = file_header_value(path, name);
    if (v || !cosmology_name(name)) return v;
    return remembered_value(path, "beside-header:" + name, [=] { return beside_header(open_now(path), name); });
}

double need_value(hid_t file, const std::string& name) {
    const auto v = snapshot_value(file, name);
    if (!v) throw Error("no " + name + " in the header");
    return *v;
}

}  // namespace lamina::h5
