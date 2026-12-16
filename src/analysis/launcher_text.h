// The launcher's words: the run tabs' option labels and the texts several tabs share, the presets, and the
// tooltips taken from the programs' own help (their '--full-help', parsed). The Qt app's run tabs read these; the
// launcher's Python (tests/reference/gui/presets.py and runspec.py's text tables) says the same until the Qt app replaces it,
// and tests/py_lamina_tabs_test.py holds the two equal (textwrap's wrapping included).
#pragma once
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "jobs.h"

namespace lamina::texts {

namespace json = boost::json;

// ---- Python's textwrap.wrap (the default TextWrapper: tabs expanded, whitespace made spaces, long words broken;
// break_on_hyphens as given), on code points
std::vector<std::string> wrap(const std::string& text, int width, bool break_on_hyphens = true);
std::string join_lines(const std::vector<std::string>& lines);
size_t code_points(const std::string& s);

// ---- the programs' help (presets.py)
std::map<std::string, std::string> parse_help(const std::string& text);    // {'--flag': description}
const std::map<std::string, std::string>& flag_help(const std::string& binary = "PS-DTFE");   // {} when not built
std::string plain_help(const std::string& text);
std::string first_sentence(const std::string& text);
std::string shorten(const std::string& text, int width = 90, int lines = 2);
std::string tooltip(const std::string& key, const std::string& binary = "PS-DTFE", int width = 90);
std::string short_tooltip(const std::string& key, const std::string& binary = "PS-DTFE", int width = 90,
                          int lines = 2);
int tip_lines(const std::string& text);            // app_widgets.tip_lines
inline constexpr int kTipWidth = 90;

// ---- labels
std::string label(const std::string& key);         // OPTION_TEXT's plain-language label ('' when unknown)
std::string ui(const std::string& key);            // LABELS: group titles, buttons ('' when unknown)
std::string field_label(const std::string& name, const std::string& fallback);   // a run tab's field name
std::string hint(const std::string& level, const std::string& msg, std::string* level_out);   // HINTS

// ---- runspec.py's text tables
struct Choice {
    std::string key, text, tip;
};
const std::vector<std::pair<std::string, std::string>>& ps_fields();    // (name, label) in the tabs' order
inline const char* const kWebFields[] = {"tweb_a", "vweb_a"};
std::string quality_tip(const std::string& q);
std::string quality_text(const std::string& estimator, const std::string& q);
extern const char* const kQualityTextPsFastSamples;
std::string favor_tip(const std::string& f);
std::string output_name(const std::string& o);
std::string output_tip(const std::string& o);
const std::vector<Choice>& stack_methods();
inline constexpr const char* kStackAxis = "z";
std::pair<std::string, std::string> run_mode_text(const std::string& mode);   // (menu text, item tip)
const std::vector<std::pair<int64_t, std::string>>& input_types();
std::string dim_text(int dim);
std::string precision_text(const std::string& p);
std::string per_text(const std::string& per);      // app.PER_TEXT

// ---- presets (presets.py)
struct Preset {
    std::string about;
    json::object settings;
};
const std::vector<std::pair<std::string, Preset>>& builtin_presets();
bool is_builtin(const std::string& name);
std::vector<std::string> preset_names(const json::object& user);
std::optional<Preset> preset(const std::string& name, const json::object& user);
extern const char* const kPresetKeys[8];
json::object capture(const json::object& spec_dict);
// the keys a preset changes in 'spec_dict' (a RunSpec / CustomSpec to_dict), the dict changed in place; 'largest'
// image plane: the biggest of 'planes' (by size)
std::vector<std::string> apply_preset(json::object& spec_dict, const json::object& settings,
                                      const std::vector<std::string>& planes);

}  // namespace lamina::texts
