// Explore's Simulation menus, grouped by kind of simulation: a heading per kind (TNG, twins, 1 Gpc boxes, ...), its runs
// below it by box and particles, finest first.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "../analysis/explore/explore_data.h"

class QComboBox;

namespace lamina::app {

using RunList = std::vector<std::shared_ptr<const explore::OutputSet>>;

// 'menu' filled with the simulations of 'outputs' (item data: explore::output_group; the headings cannot be chosen),
// after what it has already; 'keep' selected when it is there, else the first simulation. Signals are not held back
void fill_simulations(QComboBox* menu, const RunList& outputs, const std::string& keep);

}  // namespace lamina::app
