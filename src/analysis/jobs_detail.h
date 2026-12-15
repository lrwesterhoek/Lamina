// The small helpers jobs.cc and its job files (jobs_pipeline.cc, ...) share: paths as pathlib reads them, Python's
// truth and equality of saved JSON values, number texts. Not part of jobs.h's interface.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "jobs.h"

namespace lamina::jobs::detail {

inline constexpr const char* kDash = "\xE2\x80\x94";
inline constexpr const char* kCube = "\xC2\xB3";
inline constexpr const char* kSquare = "\xC2\xB2";

bool contains(const std::vector<std::string>& v, const std::string& x);
template <size_t N>
bool one_of(const char* const (&arr)[N], const std::string& x) {
    for (const char* a : arr)
        if (x == a) return true;
    return false;
}
bool is_file(const std::string& p);
bool is_dir(const std::string& p);
bool exists(const std::string& p);
std::string join(const std::string& a, const std::string& b);   // a / b, as pathlib
std::string name_of(const std::string& p);                       // pathlib's .name
std::string expanded(const std::string& p);                      // Path(p).expanduser()
std::string fmt(const char* f, double v);                        // printf of one double
std::string snap3(int64_t n);                                    // f'{n:03d}'
bool truthy(const json::value& v);                               // bool(v)
bool is_true(const json::value& v);                              // v is True
bool is_false(const json::value& v);                             // v is False
bool py_equal(const json::value& a, const json::value& b);       // a == b (True == 1 == 1.0)
json::value sorted(const json::value& v);                        // for json.dumps(..., sort_keys=True)
json::array str_array(const std::vector<std::string>& v);

}  // namespace lamina::jobs::detail
