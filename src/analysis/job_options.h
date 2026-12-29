// Reads and saves a job by its class's list of options ('each_option' in jobs.h, jobqueue.h and sim_jobs.h: each once, with its key
// in the JSON, its member and what holds of it).
#pragma once
#include <stdexcept>
#include <string>
#include <vector>

#include "jobs_detail.h"

namespace lamina::jobs {

// As the launcher read its jobs: a value of another kind leaves the default, a number in text counts
struct Lenient {
    static void read(const char*, const json::value& v, std::string& out) {
        if (v.is_string()) out = std::string(v.as_string());
    }
    static void read(const char*, const json::value& v, bool& out) { out = detail::truthy(v); }
    static void read(const char*, const json::value& v, int64_t& out) {
        if (const auto i = runlog::py_int(v)) out = *i;
    }
    static void read(const char*, const json::value& v, double& out) {
        if (const auto f = runlog::py_float(v)) out = *f;
    }
    static void read(const char*, const json::value& v, json::value& out) { out = v; }
    static void read(const char*, const json::value& v, std::vector<std::string>& out) {
        if (!v.is_array()) return;
        out.clear();
        for (const auto& x : v.as_array()) out.push_back(machine::py_str(x));
    }
    static void read(const char*, const json::value& v, std::vector<int64_t>& out) {
        if (!v.is_array()) return;
        out.clear();
        for (const auto& x : v.as_array())
            if (const auto i = runlog::py_int(x)) out.push_back(*i);
    }
    static void read(const char*, const json::value& v, std::vector<double>& out) {
        if (!v.is_array()) return;
        out.clear();
        for (const auto& x : v.as_array())
            if (const auto f = runlog::py_float(x)) out.push_back(*f);
    }
};

// The app's own jobs: a value of another kind is refused
struct Strict {
    [[noreturn]] static void refuse(const char* key, const char* why) { throw std::invalid_argument(std::string("'") + key + "' " + why); }
    static void read(const char* key, const json::value& v, std::string& out) {
        if (!v.is_string()) refuse(key, "is not text");
        out = std::string(v.as_string());
    }
    static void read(const char* key, const json::value& v, bool& out) {
        if (!v.is_bool()) refuse(key, "is not true or false");
        out = v.as_bool();
    }
    template <class Int>
        requires std::is_integral_v<Int>
    static void read(const char* key, const json::value& v, Int& out) {
        if (!v.is_int64() && !v.is_uint64()) refuse(key, "is not a whole number");
        out = v.to_number<Int>();
    }
    static void read(const char* key, const json::value& v, std::vector<std::string>& out) {
        if (!v.is_array()) refuse(key, "is not a list");
        for (const auto& x : v.as_array()) {
            if (!x.is_string()) refuse(key, "holds something other than text");
            out.emplace_back(x.as_string());
        }
    }
};

template <class Job, class How = Lenient>
Job read_options(const json::object& d) {
    Job job;
    Job::each_option([&](const char* key, auto member, unsigned = 0) {
        if (const json::value* v = d.if_contains(key)) How::read(key, *v, job.*member);
    });
    return job;
}

template <class Job>
json::object saved_options(const Job& job) {
    static const Job plain{};
    json::object d;
    Job::each_option([&](const char* key, auto member, unsigned is = 0) {
        if (!(is & kWhenSet) || job.*member != plain.*member) d[key] = json::value_from(job.*member);
    });
    return d;
}

template <class Job>
std::vector<std::string> option_keys(OptionIs what) {
    std::vector<std::string> out;
    Job::each_option([&](const char* key, auto, unsigned is = 0) {
        if (is & what) out.emplace_back(key);
    });
    return out;
}

}  // namespace lamina::jobs
