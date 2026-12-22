// What a Slurm batch job gives the program running in it: the job's nodes and MPI tasks, and the time left before
// Slurm stops it. Outside a job (no SLURM_JOB_ID) every answer is "none". The job's CPUs and memory on this node are
// in machine_limits.h (they also hold in containers and other cgroup-limited sessions).
#pragma once

#include <cctype>
#include <cstdlib>
#include <ctime>
#include <string>

#include "proc.h"

namespace lamina::batch_job {

inline std::string env(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

// a whole number from the environment, 0 when unset or not a number ("128(x2)" style lists give their first value)
inline long env_count(const char* name) {
    const std::string s = env(name);
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    return end != s.c_str() && v > 0 ? v : 0;
}

inline bool in_slurm() { return !env("SLURM_JOB_ID").empty(); }

// the nodes of this job (1 outside a job)
inline int nodes() {
    if (!in_slurm()) return 1;
    long n = env_count("SLURM_JOB_NUM_NODES");
    if (!n) n = env_count("SLURM_NNODES");
    return n > 0 ? int(n) : 1;
}

// the MPI tasks this job was given (--ntasks), 0 when none were asked for or outside a job
inline int tasks() { return in_slurm() ? int(env_count("SLURM_NTASKS")) : 0; }

// Slurm's time format: [days-]hours:minutes:seconds, minutes:seconds or minutes; -1 for UNLIMITED, NOT_SET or junk
inline double parse_duration(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return -1.;
    double days = 0.;
    const size_t dash = s.find('-');
    if (dash != std::string::npos) {
        days = std::atof(s.substr(0, dash).c_str());
        s = s.substr(dash + 1);
    }
    double part[3] = {0., 0., 0.};
    int n = 0;
    size_t start = 0;
    for (;;) {
        const size_t c = s.find(':', start);
        const std::string piece = s.substr(start, c == std::string::npos ? std::string::npos : c - start);
        if (piece.empty() || n == 3) return -1.;
        for (char ch : piece)
            if (!std::isdigit(static_cast<unsigned char>(ch))) return -1.;
        part[n++] = std::atof(piece.c_str());
        if (c == std::string::npos) break;
        start = c + 1;
    }
    const bool with_days = dash != std::string::npos;
    double secs = 0.;
    if (n == 1) secs = with_days ? 3600. * part[0] : 60. * part[0];               // days-hours, or minutes
    else if (n == 2) secs = with_days ? 3600. * part[0] + 60. * part[1]           // days-hours:minutes
                                      : 60. * part[0] + part[1];                  // minutes:seconds
    else secs = 3600. * part[0] + 60. * part[1] + part[2];                        // [days-]hours:minutes:seconds
    return 86400. * days + secs;
}

// Seconds until Slurm stops this job: from SLURM_JOB_END_TIME (newer Slurm), else from squeue's time left; -1 outside
// a job, for a job without a limit, or when neither can be read. LAMINA_JOB_SECONDS_LEFT overrides (tests).
inline double seconds_left() {
    if (const std::string o = env("LAMINA_JOB_SECONDS_LEFT"); !o.empty()) return std::atof(o.c_str());
    if (!in_slurm()) return -1.;
    if (const long end = env_count("SLURM_JOB_END_TIME"); end > 0) {
        const double left = double(end) - double(std::time(nullptr));
        if (left > 0) return left;
    }
    if (which("squeue").empty()) return -1.;
    const auto out = run_capture({"squeue", "-h", "-j", env("SLURM_JOB_ID"), "-o", "%L"}, 30.);
    return out ? parse_duration(*out) : -1.;
}

}  // namespace lamina::batch_job
