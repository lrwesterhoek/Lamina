// The tables the analysis subcommands write (HDF5): named datasets of numbers with their shapes, and
// attributes (numbers and strings) for what defines them. Written to '<path>.<pid>.partial' and renamed when complete, so
// a table that exists is whole, also where two write the same one. The plot scripts read them with h5py and only draw.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "h5util.h"

namespace lamina {

// What writers that were ended on the way left in a folder: '<start>…<pid>.partial' of a program that is gone from this
// machine, not written for that many hours
void remove_partials(const std::string& folder, const std::string& start, double older_h = 0);
// A folder of kept tables: such halves of yesterday, and of its .hdf5 files the least recently used past 'cap' bytes, never 'keep'
void prune_kept(const std::string& keep, double cap);

class TableWriter {
public:
    explicit TableWriter(const std::string& path);
    ~TableWriter();
    // 'dims' empty: a 1D dataset of v.size() values
    void f64(const std::string& name, const std::vector<double>& v, std::vector<hsize_t> dims = {});
    void f32(const std::string& name, const std::vector<float>& v, std::vector<hsize_t> dims = {});
    void i64(const std::string& name, const std::vector<int64_t>& v, std::vector<hsize_t> dims = {});
    void i32(const std::string& name, const std::vector<int32_t>& v, std::vector<hsize_t> dims = {});
    void u8(const std::string& name, const std::vector<uint8_t>& v, std::vector<hsize_t> dims = {});
    void i8(const std::string& name, const std::vector<int8_t>& v, std::vector<hsize_t> dims = {});
    // a group, for datasets named '<group>/<name>' (h5py's create_group)
    void group(const std::string& name);
    void strings(const std::string& name, const std::vector<std::string>& v);
    void attr(const std::string& name, double v);
    void attr(const std::string& name, int64_t v);
    void attr(const std::string& name, int v) { attr(name, int64_t(v)); }
    void attr(const std::string& name, bool v) { attr(name, int64_t(v)); }
    void attr(const std::string& name, const std::string& v);
    void attr(const std::string& name, const char* v) { attr(name, std::string(v)); }
    void attr_strings(const std::string& name, const std::vector<std::string>& v);
    // a string attribute of a dataset or group already written ('voids/x': h5py's f[object].attrs[name] = v)
    void object_attr(const std::string& object, const std::string& name, const std::string& v);
    // every attribute of src (an open table) but those in 'without', replaced by later attr() calls
    void copy_attrs_from(hid_t src, const std::vector<std::string>& without = {});
    void close();                   // flush, then rename into place; throws h5::Error on failure

private:
    void data(const std::string& name, hid_t type, const void* buf, size_t count, std::vector<hsize_t> dims);
    std::string path_, tmp_;
    h5::Id file_;
    bool whole_ = false;            // in place under its own name
};

// A table read back (lamina profiles --restack): whole datasets as float64 / int64, attributes by name.
class TableReader {
public:
    explicit TableReader(const std::string& path);
    bool has(const std::string& name) const;
    // the dataset's values (row-major) and, when 'dims' is given, its shape; throws when absent
    std::vector<double> f64(const std::string& name, std::vector<hsize_t>* dims = nullptr) const;
    std::vector<int64_t> i64(const std::string& name) const;
    std::vector<std::string> strings(const std::string& name) const;
    double attr_f64(const std::string& name) const;
    int64_t attr_i64(const std::string& name) const;
    std::string attr_str(const std::string& name) const;
    hid_t id() const { return file_; }

private:
    std::string path_;
    h5::Id file_;
};

}  // namespace lamina
