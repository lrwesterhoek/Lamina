// The saved figure of one map, with the chart under it.
#pragma once

#include <string>

#include <boost/json.hpp>

#include "figure_io.h"

namespace lamina::app::save::drawing {

// the map figure written to 'out'; a note for the status line ("": none)
std::string map_figure(const std::string& folder, const boost::json::object& b, const boost::json::object& opts, const std::string& fmt,
                       const std::string& out);

// The map at full resolution: the screen's colours one picture pixel per data
// pixel, the overlays drawn at 100 dpi (in a PDF or an SVG as vectors, a PDF's flow lines a picture at 100 dpi). A note for the
// status line, as map_figure
std::string full_pixels(const std::string& folder, const boost::json::object& b, const boost::json::object& opts, const std::string& fmt,
                        const std::string& out);

}  // namespace lamina::app::save::drawing
