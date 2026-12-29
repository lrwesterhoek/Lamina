// A thin layer over the HDF5 C API for the lamina tools that copy and rewrite HDF5 files (merge, ics): ids that close
// themselves, the error stack in words, attributes read, written and copied with their own types, rows of a dataset
// read and written as a block.
#pragma once
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hdf5.h>

namespace lamina::h5 {

// One thread in HDF5 at a time: its library is not thread-safe unless built so (Homebrew's is not), and the app reads
// headers and catalogues while its workers read particles. Every function here takes it; code that calls HDF5 itself
// holds one meanwhile.
class Gate {
public:
    Gate() : lock_(mutex()) {}

private:
    static std::recursive_mutex& mutex() {
        static std::recursive_mutex* const m = new std::recursive_mutex;     // (never destroyed: workers may outlive main)
        return *m;
    }
    std::lock_guard<std::recursive_mutex> lock_;
};

// The words of the HDF5 error stack: "<what the call failed to do> (<the innermost reason>)"; the stack is cleared.
std::string error_text();
// Stop HDF5 from printing its error stack (the tools say what failed in their own words).
void quiet();

// An HDF5 id of any kind, closed when it goes.
class Id {
public:
    Id() = default;
    explicit Id(hid_t id) : id_(id) {}
    Id(Id&& o) noexcept : id_(o.id_) { o.id_ = -1; }
    Id& operator=(Id&& o) noexcept {
        if (this != &o) {
            reset();
            id_ = o.id_;
            o.id_ = -1;
        }
        return *this;
    }
    Id(const Id&) = delete;
    Id& operator=(const Id&) = delete;
    ~Id() { reset(); }
    void reset();
    // Close now and say whether that worked (a file's close writes what is left: a full disk shows here).
    bool close();
    // A file could not be closed (a full disk): HDF5 falls over it as the program ends, which then has to leave by _Exit
    static bool file_lost();
    hid_t get() const { return id_; }
    operator hid_t() const { return id_; }
    bool ok() const { return id_ >= 0; }

private:
    hid_t id_ = -1;
};

// Thrown by the helpers below with error_text() appended.
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

Id open_file(const std::string& path, unsigned flags = H5F_ACC_RDONLY);     // throws Error
Id create_file(const std::string& path, bool exclusive = false);           // H5F_ACC_TRUNC / H5F_ACC_EXCL
bool exists(hid_t loc, const std::string& path);                           // a link 'path' (a/b) under loc
bool is_dataset(hid_t loc, const std::string& name);
bool is_group(hid_t loc, const std::string& name);
Id open_group(hid_t loc, const std::string& name);
Id open_dataset(hid_t loc, const std::string& name);
Id create_group(hid_t loc, const std::string& name);
Id require_group(hid_t loc, const std::string& name);
// The members of a group in name order (what h5py iterates), and only the datasets / only the rest.
std::vector<std::string> members(hid_t group);
// H5Ocopy of 'name' under src to 'dst_name' under dst (h5py's Group.copy).
void copy_object(hid_t src, const std::string& name, hid_t dst, const std::string& dst_name);

// A dataset's shape and type.
struct Shape {
    std::vector<hsize_t> dims;
    hsize_t rows() const { return dims.empty() ? 0 : dims[0]; }
    hsize_t row_elems() const;                     // product of the dims after the first (1 for a 1D dataset)
    bool scalar() const { return dims.empty(); }
    std::vector<hsize_t> tail() const { return dims.empty() ? dims : std::vector<hsize_t>(dims.begin() + 1, dims.end()); }
};
Shape shape_of(hid_t dset);
Id type_of(hid_t dset);                            // the file type (a copy)
bool same_type(hid_t a, hid_t b);
bool is_float(hid_t type);
bool is_integer(hid_t type);
size_t type_size(hid_t type);
// A dataset at its full size, in one piece (contiguous), of the given file type.
Id create_dataset(hid_t loc, const std::string& name, hid_t type, const std::vector<hsize_t>& dims);

// Rows lo .. lo+n of a dataset (all its other dims), as 'memtype' into buf / from buf; a scalar dataset reads whole.
void read_rows(hid_t dset, hsize_t lo, hsize_t n, hid_t memtype, void* buf);
void write_rows(hid_t dset, hsize_t lo, hsize_t n, hid_t memtype, const void* buf);
// The listed rows of a 1D or 2D dataset (every column), in the list's order, as 'memtype' into buf: one read, each
// chunk touched once when the list is ascending (in place of a read per row)
void read_row_list(hid_t dset, const std::vector<hsize_t>& rows, hid_t memtype, void* buf);

// Attributes.
bool has_attr(hid_t obj, const std::string& name);
std::vector<std::string> attr_names(hid_t obj);                       // name order
std::vector<double> attr_doubles(hid_t obj, const std::string& name); // every value, as double; throws when absent
std::vector<int64_t> attr_ints(hid_t obj, const std::string& name);
std::vector<hsize_t> attr_dims(hid_t obj, const std::string& name);   // empty for a scalar
bool attr_is_float(hid_t obj, const std::string& name);
// Write (replacing one of that name) a float64 / int64 / uint32 attribute: scalar when dims is empty.
void set_attr_f64(hid_t obj, const std::string& name, const std::vector<double>& v, const std::vector<hsize_t>& dims);
void set_attr_f64(hid_t obj, const std::string& name, double v);
void set_attr_i64(hid_t obj, const std::string& name, const std::vector<int64_t>& v, const std::vector<hsize_t>& dims);
void set_attr_i64(hid_t obj, const std::string& name, int64_t v);
void set_attr_u32(hid_t obj, const std::string& name, const std::vector<uint32_t>& v, const std::vector<hsize_t>& dims);
// Copy attribute 'name' of src to dst with its own type and shape (replacing one of that name there).
void copy_attr(hid_t src, const std::string& name, hid_t dst);
void copy_attrs(hid_t src, hid_t dst);

// A snapshot's value by the name Gadget gives it, wherever the code that wrote the file keeps it (an array's first
// element; nullopt: the file has none, or its box is no cube (to 1e-10 of a side), which no program here reads). header_value: from the
// Header, 'Time' always the scale factor (SWIFT's own is the cosmic time, beside 'Scale-factor'). beside_header:
// HubbleParam, Omega0, OmegaLambda, OmegaBaryon, DarkEnergyW0 and DarkEnergyWa (cosmology_name) from Gadget-4's
// /Parameters or SWIFT's /Cosmology (h, Omega_m, ...). snapshot_value: either, the Header first.
std::optional<double> header_value(hid_t file, const std::string& name);
std::optional<double> beside_header(hid_t file, const std::string& name);
std::optional<double> snapshot_value(hid_t file, const std::string& name);
// ... of a binary Gadget snapshot (format 1 or 2) by its path: Time, Redshift, BoxSize, HubbleParam, Omega0 or OmegaLambda
// of its header; nullopt for any other file or name
std::optional<double> binary_header_value(const std::string& path, const std::string& name);
// Either's, of a snapshot by its path, remembered between scans and launches (util.h remembered_value; nullopt also for a file
// that cannot be opened now). file_value: beside the header too.
std::optional<double> file_header_value(const std::string& path, const std::string& name);
std::optional<double> file_value(const std::string& path, const std::string& name);
Id open_now(const std::string& path);                 // for remembered_value: a file that cannot be opened now throws Unread
double need_value(hid_t file, const std::string& name);                       // (an Error without it)
bool cosmology_name(const std::string& name);
bool is_swift(hid_t file);                         // by its Scale-factor and /Cosmology

}  // namespace lamina::h5
