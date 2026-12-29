// The lines of 'lamina dmo', 'lamina box-set' and 'lamina zoom' that say what a run takes: one form and one order in
// all three (memory, disk, time, force mesh, then the rest, then the warnings), which the app's windows show
// (app/sim_window.cc).
#pragma once
#include <string>

#include "util.h"

namespace lamina::plan_lines {

inline std::string memory(double need_gb, double ram_gb, const std::string& whose = "this computer's ") {
    return "  memory: " + fmt_g(need_gb, 3) + " GB" + (ram_gb > 0. ? " of " + whose + fmt_g(ram_gb, 3) + " GB" : std::string());
}
// 'factor': cells per particle spacing (0: not one number)
inline std::string mesh(int cells, double factor = 0.) {
    return "  force mesh: " + std::to_string(cells) + "^3" +
           (factor > 0. ? " (" + fmt_g(factor, 3) + (factor == 1. ? " cell" : " cells") + " per particle spacing)" : std::string());
}
// the open programs' memory would go to compressed memory and swap (on the system disk) for the whole run; '' there is room
inline std::string little_free(double need_gb) {
    const double free_gb = available_memory_bytes() / gb::kMemory;
    return free_gb > 0. && need_gb > free_gb ? "  WARNING: only " + fmt_g(free_gb, 3) + " GB of memory is free now: quit other programs first" : "";
}
inline const char* const kCoarse = "  WARNING: coarse forces: lower --particles";      // (one mesh cell per particle spacing)

}  // namespace lamina::plan_lines
