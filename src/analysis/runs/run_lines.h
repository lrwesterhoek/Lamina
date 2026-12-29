// What 'lamina stack', 'twin', 'zoom' and 'box-set' say while they run: a short line on the screen; its full form in the
// run's own log file, and on the screen with --verbose (LAMINA_VERBOSE=2 or 3).
#pragma once
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>

#include "../../env_knobs.h"
#include "../../posix_compat.h"

char const* dtfeBuildRevision();   // build_info.cc
char const* dtfeBuildTime();

namespace lamina {

inline constexpr const char* kVerboseHelp = "print every step on the screen";

inline bool& verbose_output() {
    static bool on = Env::verboseLevel() > 1;
    return on;
}

inline std::string version_line() { return std::string("lamina ") + dtfeBuildRevision() + " (built " + dtfeBuildTime() + ")"; }

// ", peak memory X GB": the most that this program, or one it ran, held at once
inline std::string peak_memory() {
    double kb = 0;
    for (const int who : {int(RUSAGE_SELF), int(RUSAGE_CHILDREN)}) {
        struct rusage ru {};
        if (getrusage(who, &ru) == 0) kb = std::max(kb, double(ru.ru_maxrss));
    }
#ifdef __APPLE__
    kb /= 1024;     // (bytes there)
#endif
    char text[64];
    std::snprintf(text, sizeof text, ", peak memory %.3g GB", kb / (1024. * 1024.));
    return text;
}

struct RunLines {
    std::ostream* log = nullptr;     // the run's own log file

    void operator()(const std::string& line) const { (*this)(line, line); }
    void operator()(const std::string& line, const std::string& full) const {
        if (verbose_output()) std::cerr << full << std::endl;
        else if (!line.empty()) std::cerr << line << std::endl;
        if (log) *log << full << std::endl;
    }
    void detail(const std::string& full) const { (*this)("", full); }
};

}  // namespace lamina
