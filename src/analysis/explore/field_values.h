// What the maps show of a field's stored values: a component, a vector's length, a curl from the vorticity tensor, the
// fold flag's grids, and the density that weights a mean over cells.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "explore_data.h"

namespace lamina::explore {

// the values a map of 'name' shows from its plane as stored: the component ('norm', 'trace ...', or by name), in
// float64, times the field's velocity factor
std::vector<double> component_values(const OutputSet& o, const std::string& name, const std::vector<double>& arr,
                                     int64_t cells, const std::string& component);
// the exact fold flag on a plane (0/1) of a periodic phase-space run (OutputSet::fold_exact)
bool fold_exact(const OutputSet& o);

// the grid whose mass weights the field's mean over cells ("": every cell counts the same): the density, for the gas's
// temperature and metallicity the gas's
std::string weight_of(const OutputSet& o, const std::string& name);
// the grids that a preview of 'name' is drawn from (the fold map: its three)
std::vector<std::string> preview_names(const OutputSet& o, const std::string& name);

}  // namespace lamina::explore
