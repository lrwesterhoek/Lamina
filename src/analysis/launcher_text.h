// The words the Qt app's run tabs share (job_tabs*.cc), the field ticks' labels, and the presets.
#pragma once
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "jobs.h"

namespace lamina::texts {

namespace json = boost::json;

// ---- labels
std::string ui(const std::string& key);           // group titles and buttons ('' when unknown)
std::string field_label(const std::string& name, const std::string& fallback);   // a run tab's field name
std::string extra_label(const std::string& option);                              // an optional field's ('lamina meanfield --extra')
std::string tng_label(const std::string& field);                                 // ... of TNG's own fields, where the row or list says whose

struct Choice {
    std::string key, text, tip;
};
const std::vector<std::pair<std::string, std::string>>& ps_fields();    // (name, label) in the tabs' order
std::string quality_tip(const std::string& q);
const std::vector<Choice>& outputs();             // the Grids tab's Output
const std::vector<Choice>& stack_methods();
const std::vector<Choice>& run_modes();           // Machine use
const std::vector<std::pair<int64_t, std::string>>& input_types();

// ---- presets
struct Preset {
    std::string about;                            // what it sets, in a line
    json::object settings;
};
const std::vector<std::pair<std::string, Preset>>& builtin_presets();
bool is_builtin(const std::string& name);
bool preset_fits(const std::string& name, bool own_file);       // (a file of one's own has no hi-res slices to choose from)
std::vector<std::string> preset_names(const json::object& user);
std::optional<Preset> preset(const std::string& name, const json::object& user);
const std::vector<std::string>& preset_keys();
json::object capture(const json::object& spec_dict);
// the keys a preset changes in 'spec_dict' (a RunSpec / CustomSpec to_dict), the dict changed in place; the 'largest'
// slice: the biggest of 'planes' (by size)
std::vector<std::string> apply_preset(json::object& spec_dict, const json::object& settings,
                                      const std::vector<std::string>& planes);

}  // namespace lamina::texts
