#include "explore_grid_request.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>

#include <QString>

#include "explore_save.h"
#include "text.h"

namespace lamina::app {

namespace ex = lamina::explore;

std::string when(const ex::OutputSet& o) {
    if (o.redshift) return save::at_redshift(*o.redshift);
    const auto k = o.title.find(" · ");
    return k == std::string::npos ? "" : o.title.substr(k + 3);
}

std::string readout_text(char x, double at_x, char y, double at_y, bool box, const std::string& cell, const std::string& value) {
    return fmt("%c = %.3f, %c = %.3f %s", x, at_x, y, at_y, box ? "Mpc" : "cells") + (cell.empty() ? "" : "   ·   " + cell) + "   ·   " +
           value;
}

std::string folder_name(const ex::OutputSet& o) { return std::filesystem::path(o.dir).filename().generic_string(); }

std::string run_name(const ex::OutputSet& o) { return o.sim.empty() ? folder_name(o) : o.sim; }

std::string run_label(const ex::OutputSet& o) {
    const std::string t = when(o);
    return run_name(o) + (t.empty() ? "" : " · " + t);
}

std::string value_text(double v, const std::string& field, const std::string& component, int dim, bool log) {
    if (!ex::class_cmap(field, component, dim).empty()) return ex::class_words(v, field, component, dim);
    return !std::isfinite(v) || (log && !(v > 0)) ? "no value" : ss(QString::number(v, 'g', 5));
}

int64_t grid_index(const ex::OutputSet& o, int axis, double position, double rel) {
    if (o.dim == 2) return 0;
    if (o.box) {
        const double lo = o.lo()[size_t(axis)], len = o.length()[size_t(axis)];
        if (position >= lo && position < lo + len)
            return std::clamp<int64_t>(int64_t(std::floor((position - lo) / (len / double(o.n)))), 0, o.n - 1);
    }
    return std::clamp<int64_t>(int64_t(std::llround(rel * double(o.n - 1))), 0, o.n - 1);
}

}  // namespace lamina::app
