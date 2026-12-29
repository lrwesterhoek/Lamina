// The small helpers jobs.cc and its job files (jobs_pipeline.cc, ...) share: paths as pathlib reads them, Python's
// truth and equality of saved JSON values, number texts. Not part of jobs.h's interface.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "jobs.h"
#include "../base/util.h"

namespace lamina::jobs::detail {

inline constexpr const char* kCube = "\xC2\xB3";
inline constexpr const char* kSquare = "\xC2\xB2";

bool contains(const std::vector<std::string>& v, const std::string& x);
template <size_t N>
bool one_of(const char* const (&arr)[N], const std::string& x) {
    for (const char* a : arr)
        if (x == a) return true;
    return false;
}
using lamina::is_dir;
using lamina::is_file;
using lamina::name_of;
bool exists(const std::string& p);
std::string join(const std::string& a, const std::string& b);   // a / b, as pathlib
std::string expanded(const std::string& p);                      // Path(p).expanduser()
std::string fmt(const char* f, double v);                        // printf of one double
std::string snap3(int64_t n);                                    // f'{n:03d}'
bool truthy(const json::value& v);                               // bool(v)
bool is_true(const json::value& v);                              // v is True
bool is_false(const json::value& v);                             // v is False
bool py_equal(const json::value& a, const json::value& b);       // a == b (True == 1 == 1.0)
json::value sorted(const json::value& v);                        // for json.dumps(..., sort_keys=True)
json::object with_advanced(json::object d, const JobSpec& s);       // a run job's saved options with its Advanced overrides
json::array str_array(const std::vector<std::string>& v);
std::string snapshots_text(const std::vector<int64_t>& snaps);   // 'snapshot 099', 'snapshots 050 099'
// 'o_ps', 'o_ps_d', 'o_2d': the folder with a program's objects
std::string objdir(const std::string& estimator, const std::string& precision, int dim = 3);
std::string not_built(const std::string& estimator, const std::string& precision = "single", int dim = 3);
// What stops a run at its start: its program is not built (double precision: precision_problems), and for PS-DTFE merged
// snapshots of a simulation without initial positions (their own or the simulation's combined_ics.hdf5)
Problems binary_problems(const std::string& estimator, const std::string& precision);
Problems initial_position_problems(const std::string& sim_path, const std::vector<int64_t>& snaps);
// What the job's driver says in a dry run (jobs_up_to_date.cc): the snapshots it would leave as they are. 'about': a new
// question about the same one takes an unanswered one's place. 'state': the times of the files the answer depends on.
struct UpToDate {
    bool known = false, asking = false;     // neither: the dry run failed or took too long
    std::set<int64_t> same;
};
UpToDate ask_up_to_date(const std::string& about, const std::vector<std::string>& argv, Env env, const std::string& state);
std::string file_stamp(const std::string& path);                 // its size and time; '-': no such file
std::string output_stamps(const std::string& folder, const std::string& name);   // each file of the set 'name' with its stamp

}  // namespace lamina::jobs::detail
