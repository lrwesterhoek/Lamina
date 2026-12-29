// The saved figure of a figure grid.
#pragma once

#include <string>

#include <boost/json.hpp>

#include "figure_io.h"

namespace lamina::app::save::drawing {

// the figure grid written to 'out'; a note for the status line ("": none)
std::string grid_figure(const std::string& folder, const boost::json::object& b, const boost::json::object& opts, const std::string& fmt,
                        const std::string& out);

// the figure grid at full resolution: the panels' picture, its contour lines,
// each panel's voids clipped to its tile and the nested zoom's squares and lines, drawn at 100 dpi (in a PDF or an SVG
// as vectors over the picture)
void grid_pixels(const std::string& folder, const boost::json::object& b, const boost::json::object& opts, const std::string& fmt,
                 const std::string& out);

}  // namespace lamina::app::save::drawing
