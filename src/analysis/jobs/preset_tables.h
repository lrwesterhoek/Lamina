// The names of the tables and class grids that Explore's presets read and that a run makes ahead (EXPLORE_TABLES, the Grids
// tab's "Voids and folds") or 'lamina explore tables' afterwards. Where they lie and what they need: preset_needs.h.
#pragma once
#include <string>
#include <vector>

namespace lamina::explore::needs {

// The tables, in the order they are made; the fates once for all the snapshots of a run
struct Table {
    const char* name;                    // EXPLORE_TABLES's word, and a preset's 'needs'
    const char* label;
    const char* about;                   // one line, for the tick
};
const std::vector<Table>& tables();
inline constexpr const char* kFates = "fates";
// Those that a list names, with spaces or commas between them ("all": every one), in the table's order; throws on an unknown one
std::vector<std::string> tables_of(const std::string& words);
// ... whether a list names one of them, and the list without it (neither throws)
bool has(const std::string& words, const std::string& name);
std::string without(const std::string& words, const std::string& name);
std::string label_of(const std::string& need);

}  // namespace lamina::explore::needs
