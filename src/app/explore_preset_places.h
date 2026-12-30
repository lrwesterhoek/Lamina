// What Explore's presets for pages of the figure grid share: places in a box, windows of whole cells about one, and a page's
// rows as the grid keeps them.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "../analysis/explore/explore_data.h"
#include "../analysis/voids/void_tables.h"
#include "explore_save.h"
#include "text.h"

namespace lamina::app::places {

using V3 = std::array<double, 3>;
using Output = std::shared_ptr<const explore::OutputSet>;

// a number to two decimals, without the zeros at its end
inline std::string short_number(double x) {
    std::string s = fmt("%.2f", x);
    while (s.back() == '0') s.pop_back();
    if (s.back() == '.') s.pop_back();
    return s == "-0" ? "0" : s;
}
inline std::string at_redshift(const explore::OutputSet& o) { return save::at_redshift(o.redshift.value_or(0)); }
inline double scale_factor(const explore::OutputSet& o) { return 1 / (1 + o.redshift.value_or(0)); }
// the run and its moment, for a page's title
inline std::string of_output(const explore::OutputSet& o) { return (o.sim.empty() ? "" : o.sim + " · ") + (o.redshift ? at_redshift(o) + " · " : ""); }

inline double from_to(double from, double to, double box, bool wraps) {       // (the shorter way)
    const double d = to - from;
    return wraps ? d - box * std::nearbyint(d / box) : d;
}
inline V3 inside(const explore::OutputSet& o, V3 p) {
    const auto lo = o.lo(), len = o.length();
    for (size_t a = 0; a < 3; a++)
        if (o.wraps()) p[a] -= len[a] * std::floor((p[a] - lo[a]) / len[a]);
    return p;
}
inline int64_t cell_of(const explore::OutputSet& o, size_t axis, double x) {
    return std::clamp<int64_t>(int64_t(std::floor((x - o.lo()[axis]) / o.cell(int(axis)))), 0, o.n - 1);
}
inline double cell_centre(const explore::OutputSet& o, size_t axis, double x) {
    return o.lo()[axis] + (double(cell_of(o, axis, x)) + 0.5) * o.cell(int(axis));
}
// half a window's side, twice a void's radius: a cell in its middle and whole cells about it, no wider than the box
inline double window_half(const explore::OutputSet& o, double radius) {
    const double cell = o.cell(0);
    const int64_t most = std::max<int64_t>(0, (o.n - 1) / 2), side = std::clamp<int64_t>(std::llround(2 * radius / cell), std::min<int64_t>(8, most), most);
    return (double(side) + 0.5) * cell;
}

// the voids of an output's own table (VoidBasins): the most cells a side it is made on (two of them a smoothing length are
// enough), and its key, another one once the density is
inline int table_cells(const explore::OutputSet& o, double sigma) {
    return sigma * 0.5 * explore::tables::kCells >= 2 * o.length()[0] ? explore::tables::kCells / 2 : explore::tables::kCells;
}
inline std::string table_key(const explore::OutputSet& o, double sigma) {
    const explore::FieldFile* f = o.file("density");
    return "each|" + (f ? explore::tables::tree_file(f->path, sigma, table_cells(o, sigma)) : o.root);
}

// output, field, component of each panel
inline boost::json::array panel_rows(const std::vector<std::array<std::string, 3>>& rows) {
    boost::json::array out;
    for (size_t i = 0; i < rows.size(); i++)
        out.push_back(boost::json::object{{"row", int64_t(i)}, {"root", rows[i][0]}, {"field", rows[i][1]}, {"component", rows[i][2]}});
    return out;
}

}  // namespace lamina::app::places
