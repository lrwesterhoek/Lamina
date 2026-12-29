#include "table_io.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <tuple>

#include "../../posix_compat.h"
#include "util.h"

namespace fs = std::filesystem;

namespace lamina {

void remove_partials(const std::string& folder, const std::string& start, double older_h) {
    static const std::string kEnd = ".partial";
    std::error_code ec;
    const auto now = fs::file_time_type::clock::now();
    for (const auto& e : fs::directory_iterator(folder.empty() ? "." : folder, ec)) {
        const std::string name = e.path().filename().generic_string();
        if (name.rfind(start, 0) != 0 || e.path().extension() != kEnd) continue;
        const size_t end = name.size() - kEnd.size(), dot = name.rfind('.', end - 1);
        if (dot == std::string::npos || dot + 1 >= end || name.find_first_not_of("0123456789", dot + 1) != end) continue;
        const long pid = std::strtol(name.c_str() + dot + 1, nullptr, 10);
        if (pid <= 0 || ::kill(pid_t(pid), 0) == 0 || errno == EPERM) continue;
        if (older_h > 0 && std::chrono::duration<double, std::ratio<3600>>(now - e.last_write_time(ec)).count() < older_h) continue;
        fs::remove(e.path(), ec);
    }
}

void prune_kept(const std::string& keep, double cap) {
    const fs::path folder = fs::path(keep).parent_path();
    remove_partials(folder.generic_string(), "", 24);       // (one of today may be of another machine at the same disk)
    std::error_code ec;
    std::vector<std::tuple<fs::file_time_type, std::string, double>> files;
    double total = 0;
    for (const auto& e : fs::directory_iterator(folder, ec)) {
        if (e.path().extension() != ".hdf5") continue;
        const double size = double(e.file_size(ec));
        if (ec) continue;
        total += size;
        if (e.path().generic_string() != fs::path(keep).generic_string()) files.emplace_back(e.last_write_time(ec), e.path().generic_string(), size);
    }
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        if (total <= cap) break;
        if (fs::remove(std::get<1>(f), ec)) total -= std::get<2>(f);
    }
}

TableWriter::TableWriter(const std::string& path) : path_(path), tmp_(path + "." + std::to_string(::getpid()) + ".partial") {
    h5::quiet();
    const fs::path dir = fs::path(path).parent_path();
    if (!dir.empty()) fs::create_directories(dir);
    remove_partials(dir.generic_string(), fs::path(path).filename().generic_string() + ".");
    file_ = h5::create_file(tmp_);
}

TableWriter::~TableWriter() {
    if (whole_) return;           // else an error on the way, or as it was finished (a full disk): leave nothing behind
    file_.reset();
    std::remove(tmp_.c_str());
}

void TableWriter::data(const std::string& name, hid_t type, const void* buf, size_t count, std::vector<hsize_t> dims) {
    if (dims.empty()) dims = {hsize_t(count)};
    hsize_t total = 1;
    for (auto d : dims) total *= d;
    if (total != count) throw h5::Error("table " + name + ": " + std::to_string(count) + " values for its shape");
    h5::Id d = h5::create_dataset(file_, name, type, dims);
    if (count && H5Dwrite(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) < 0)
        throw h5::Error("Unable to write " + name + " (" + h5::error_text() + ")");
}

void TableWriter::f64(const std::string& name, const std::vector<double>& v, std::vector<hsize_t> dims) {
    data(name, H5T_NATIVE_DOUBLE, v.data(), v.size(), std::move(dims));
}
void TableWriter::f32(const std::string& name, const std::vector<float>& v, std::vector<hsize_t> dims) {
    data(name, H5T_NATIVE_FLOAT, v.data(), v.size(), std::move(dims));
}
void TableWriter::i64(const std::string& name, const std::vector<int64_t>& v, std::vector<hsize_t> dims) {
    data(name, H5T_NATIVE_INT64, v.data(), v.size(), std::move(dims));
}
void TableWriter::i32(const std::string& name, const std::vector<int32_t>& v, std::vector<hsize_t> dims) {
    data(name, H5T_NATIVE_INT32, v.data(), v.size(), std::move(dims));
}
void TableWriter::u8(const std::string& name, const std::vector<uint8_t>& v, std::vector<hsize_t> dims) {
    data(name, H5T_NATIVE_UINT8, v.data(), v.size(), std::move(dims));
}
void TableWriter::i8(const std::string& name, const std::vector<int8_t>& v, std::vector<hsize_t> dims) {
    data(name, H5T_NATIVE_INT8, v.data(), v.size(), std::move(dims));
}

void TableWriter::group(const std::string& name) { h5::create_group(file_, name); }

namespace {
h5::Id vlen_utf8() {
    h5::Id t(H5Tcopy(H5T_C_S1));
    H5Tset_size(t, H5T_VARIABLE);
    H5Tset_cset(t, H5T_CSET_UTF8);
    return t;
}
}  // namespace

void TableWriter::strings(const std::string& name, const std::vector<std::string>& v) {
    h5::Id t = vlen_utf8();
    std::vector<const char*> p;
    for (const auto& s : v) p.push_back(s.c_str());
    data(name, t, p.data(), p.size(), {});
}

void TableWriter::attr(const std::string& name, double v) { h5::set_attr_f64(file_, name, v); }
void TableWriter::attr(const std::string& name, int64_t v) { h5::set_attr_i64(file_, name, v); }

namespace {
void string_attr(hid_t obj, const std::string& name, const std::string& v) {
    h5::Id t = vlen_utf8();
    h5::Id sp(H5Screate(H5S_SCALAR));
    if (H5Aexists(obj, name.c_str()) > 0) H5Adelete(obj, name.c_str());
    h5::Id a(H5Acreate2(obj, name.c_str(), t, sp, H5P_DEFAULT, H5P_DEFAULT));
    const char* p = v.c_str();
    if (!a.ok() || H5Awrite(a, t, &p) < 0) throw h5::Error("Unable to write attribute " + name + " (" + h5::error_text() + ")");
}
}  // namespace

void TableWriter::attr(const std::string& name, const std::string& v) { string_attr(file_, name, v); }

void TableWriter::object_attr(const std::string& object, const std::string& name, const std::string& v) {
    h5::Id o(H5Oopen(file_, object.c_str(), H5P_DEFAULT));
    if (!o.ok()) throw h5::Error("Unable to open " + object + " (" + h5::error_text() + ")");
    string_attr(o, name, v);
}

void TableWriter::attr_strings(const std::string& name, const std::vector<std::string>& v) {
    h5::Id t = vlen_utf8();
    const hsize_t n = v.size();
    h5::Id sp(H5Screate_simple(1, &n, nullptr));
    if (H5Aexists(file_, name.c_str()) > 0) H5Adelete(file_, name.c_str());
    h5::Id a(H5Acreate2(file_, name.c_str(), t, sp, H5P_DEFAULT, H5P_DEFAULT));
    std::vector<const char*> p;
    for (const auto& s : v) p.push_back(s.c_str());
    if (!a.ok() || (n && H5Awrite(a, t, p.data()) < 0))
        throw h5::Error("Unable to write attribute " + name + " (" + h5::error_text() + ")");
}

void TableWriter::copy_attrs_from(hid_t src, const std::vector<std::string>& without) {
    for (const std::string& n : h5::attr_names(src))
        if (std::find(without.begin(), without.end(), n) == without.end()) h5::copy_attr(src, n, file_);
}

void TableWriter::close() {
    if (!file_.close()) throw h5::Error("Unable to finish " + tmp_ + " (" + h5::error_text() + ")");
    put_in_place(tmp_, path_);
    whole_ = true;
}

TableReader::TableReader(const std::string& path) : path_(path) {
    h5::quiet();
    file_ = h5::open_file(path);
}

bool TableReader::has(const std::string& name) const { return h5::is_dataset(file_, name); }

namespace {
template <class T>
std::vector<T> read_all(hid_t file, const std::string& path, const std::string& name, hid_t memtype,
                        std::vector<hsize_t>* dims) {
    const h5::Gate gate;               // (the app reads tables on threads of its own)
    if (!h5::is_dataset(file, name)) throw h5::Error(path + " has no dataset " + name);
    h5::Id d = h5::open_dataset(file, name);
    const h5::Shape sh = h5::shape_of(d);
    hsize_t total = 1;
    for (auto x : sh.dims) total *= x;
    std::vector<T> v(static_cast<size_t>(total));
    if (total && H5Dread(d, memtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) < 0)
        throw h5::Error("Unable to read " + name + " of " + path + " (" + h5::error_text() + ")");
    if (dims) *dims = sh.dims;
    return v;
}
}  // namespace

std::vector<double> TableReader::f64(const std::string& name, std::vector<hsize_t>* dims) const {
    return read_all<double>(file_, path_, name, H5T_NATIVE_DOUBLE, dims);
}
std::vector<int64_t> TableReader::i64(const std::string& name) const {
    return read_all<int64_t>(file_, path_, name, H5T_NATIVE_INT64, nullptr);
}
std::vector<std::string> TableReader::strings(const std::string& name) const {
    const h5::Gate gate;
    const h5::Id t = vlen_utf8(), d = h5::open_dataset(file_, name), space(H5Dget_space(d));
    std::vector<char*> p = read_all<char*>(file_, path_, name, t, nullptr);
    std::vector<std::string> v;
    for (const char* s : p) v.emplace_back(s ? s : "");
    if (!p.empty()) H5Dvlen_reclaim(t, space, H5P_DEFAULT, p.data());
    return v;
}
double TableReader::attr_f64(const std::string& name) const { return h5::attr_doubles(file_, name).at(0); }
int64_t TableReader::attr_i64(const std::string& name) const { return h5::attr_ints(file_, name).at(0); }

std::string TableReader::attr_str(const std::string& name) const {
    const h5::Gate gate;
    if (!h5::has_attr(file_, name)) throw h5::Error(path_ + " has no attribute " + name);
    h5::Id a(H5Aopen(file_, name.c_str(), H5P_DEFAULT));
    h5::Id ft(H5Aget_type(a));
    if (H5Tget_class(ft) != H5T_STRING) throw h5::Error(path_ + ": attribute " + name + " is not a string");
    std::string out;
    if (H5Tis_variable_str(ft) > 0) {
        h5::Id t = vlen_utf8();
        char* p = nullptr;
        if (H5Aread(a, t, &p) < 0) throw h5::Error("Unable to read attribute " + name);
        out = p ? p : "";
        H5free_memory(p);
    } else {
        std::vector<char> buf(H5Tget_size(ft) + 1, '\0');
        if (H5Aread(a, ft, buf.data()) < 0) throw h5::Error("Unable to read attribute " + name);
        out = buf.data();
    }
    return out;
}

}  // namespace lamina
