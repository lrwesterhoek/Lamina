// Slice stacks (lamina stack writes them; python/dtfelib/pointstack.py and the launcher's Explore read them): a folder
// with one raw little-endian array per field in C order (slices, nv, nu[, components]), 'stack.json' (the geometry,
// the fields, the server's options) and 'done.u8' (one byte per slice, 1 once it is written). Stream counts above
// 65535 are 65535 in 'streams.u16' and exact in 'streams.u16.over' (records of the cell's flat index as uint64 and the
// count as uint32). A field's column copy '<file>.cols' holds it in (nu, slices, nv[, components]) order and is used
// while 'columns.json' records the slices written now.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "util.h"

namespace lamina {

inline const char* const kStackFormat = "lamina-pointstack-1";
inline const char* const kColumnsFormat = "lamina-pointstack-columns-1";
inline constexpr int64_t kStreamsMax = 65535;

struct StackField {
    std::string name, file, dtype;   // dtype as numpy names it: "<f4", "<u2", "u1"
    int comps = 1, item = 4;
    std::string unit, meaning, exact_meaning;
};
const std::vector<StackField>& stack_fields();      // pointstack.FIELDS, in its order
const StackField* stack_field(const std::string& name);
std::string stack_meaning(const std::string& name, const std::string& method);
int64_t stack_field_bytes(const std::string& name, int64_t slices, int64_t nv, int64_t nu);

// (w, u, v) axis indices of a slice perpendicular to 'axis' ("x" | "y" | "z"): cyclic, z -> (x, y).
std::array<int, 3> plane_axes(const std::string& axis);
// n cell-centre positions across [a0, a1] (pointstack.slice_coords / pixel_coords, numpy's rounding).
std::vector<double> centre_coords(double a0, double a1, int64_t n);

std::string sha1_hex(const void* data, size_t n);

struct PointStack {
    explicit PointStack(const std::string& path);
    std::string path;
    json::object side;
    std::string axis, method;
    int64_t slices = 0, nv = 0, nu = 0;
    std::vector<std::string> fields;
    std::vector<uint8_t> done() const;             // 0/1 per slice
    std::string done_key() const;                   // sha1 of done() as numpy's bool bytes
    bool columns_ready(const std::string& name) const;
    std::string describe() const;                   // PointStack.__repr__
};

// Write the column copies of 'fields' (all the stack holds when empty), 'memory' bytes of slices at a time; a copy
// that is current is kept unless 'force'. Returns {field: seconds} of those written.
std::vector<std::pair<std::string, double>> write_columns(const std::string& path, const std::vector<std::string>& fields, double memory,
                                            const std::function<void(const std::string&)>& progress, bool force);

}  // namespace lamina
