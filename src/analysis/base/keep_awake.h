// A long run's computer: a warning when it runs on its battery, and no idle sleep while this program runs (macOS).
#pragma once

#include <functional>
#include <memory>
#include <string>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "proc.h"

namespace lamina {

inline void mind_the_power(const std::function<void(const std::string&)>& say) {
    if (!which("pmset").empty()) {
        const auto batt = run_capture({"pmset", "-g", "batt"}, 10.);
        if (batt && batt->find("'Battery Power'") != std::string::npos)
            say("  WARNING: this computer runs on its battery: plug the charger in, or a long run ends with it");
    }
#if !defined(_WIN32)
    if (const std::string exe = which("caffeinate"); !exe.empty()) {
        try {
            static std::unique_ptr<Child> awake;   // (it ends with this program)
            ChildSpec spec;
            spec.argv = {exe, "-i", "-m", "-w", std::to_string(getpid())};
            awake = std::make_unique<Child>(spec);
        } catch (const std::exception&) {
        }
    }
#endif
}

}  // namespace lamina
