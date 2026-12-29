// One record per output: '<dir>/<prefix>.manifest.json' says how each part of the output was made and from what, in
// place of a stamp file per step. Its sections:
//   "run"        the binary's run as the drivers recorded it once it ended well: the program, its arguments and build,
//                and every file it wrote as it left them (size, mtime), checked against the run's own plan
//                ('--list-outputs'); the drivers skip a run whose record still holds (resumable steps);
//   "meanfield"  'lamina meanfield': the velocity (and density) grid it was made from and the files it wrote
//                (the object '<prefix>.meanfield.json' held before);
//   "tng_fields" 'lamina tng-fields': per field, the grid it wrote, the files its columns came from and how they were sampled;
//   "coarse"     'lamina coarse': per level ("512", "256"), the full grids each copy was made from and its rule
//                (the object of 'coarse<L>/<prefix>.coarse.json', which a run that made the copies itself leaves there);
//   "bricks"     'lamina bricks': the fast-read copies '<dir>/bricks/<prefix>.<suffix>' and the grids they copy
//                (bricks.h: the format).
// The old per-step stamps are still read where an output has no manifest section for that step yet, and removed when
// the step writes its section. Every write takes a lock on the folder and replaces the file whole (a rename), so two
// steps writing at once keep each other's sections. Python reads the same file (dtfelib.io.manifest_section).
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "../base/util.h"

namespace lamina {

std::string manifest_path(const std::string& root);                  // '<root>.manifest.json'
// The output root a velocity grid file belongs to: '<dir>/<prefix>.a_vel' -> '<dir>/<prefix>'.
std::string root_of_grid(const std::string& grid_file);
// The whole manifest; nullopt when there is none (or it is not a JSON object).
std::optional<json::object> read_manifest(const std::string& root);
// One section; nullopt when the manifest or the section is missing.
std::optional<json::object> manifest_section(const std::string& root, const std::string& key);
// Change the manifest under the folder's lock: 'edit' gets the current object (empty when there is none) and changes
// it; the file is then written whole. An object left with no section removes the file.
void update_manifest(const std::string& root, const std::function<void(json::object&)>& edit);
// Set one section, or remove it (nullopt).
void set_manifest_section(const std::string& root, const std::string& key, const std::optional<json::object>& value);

// (tool_manifest.cc, lamina only) The run record: the files a run of 'cmd' (the binary, its input, the output root,
// its options) wrote, from the binary's own plan ('--list-outputs'), set as the "run" section. Not recorded ('why'
// says why): no_plan when the binary lists no files (an older build), mismatch when a file it is sure of is missing
// or has another size.
enum class RunRecord { recorded, no_plan, mismatch };
RunRecord record_run(const std::vector<std::string>& cmd, std::string& why, double timeout = 30.0);
// Does the run record of 'root' still hold for 'cmd': the same arguments (but for the split into partitions and the paddings,
// which move a grid's last digits at most) and binary (size, mtime), the same input files (every argument naming a file: size,
// mtime) and every file it lists as it was left, and would 'cmd' take the same velocity gradient and make no file that run
// left out (the variables the binary reads)? 'why' says what changed when not.
bool run_record_holds(const std::vector<std::string>& cmd, std::string& why);
// The same, but the exact extras 'lamina run' adds for MEAN_FIELD_EXTRA ('momentum_a', 'densityGradient_a' with
// '--exact-extras-cpu-only', the flag marking them as the driver's) left out of either side's arguments: a run that
// deposited them still serves a command that no longer asks for them, and one without them a command that does (the
// mean-field step makes them from the grids). 'record_had' says whether the record's command carried them.
bool run_record_holds_but_extras(const std::vector<std::string>& cmd, std::string& why, bool& record_had);
// Would the recorded run itself, made again now by the same build of 'program', take another velocity gradient or make a file
// that it left out, of those 'asked' for (suffixes: 'a_velRho')? Another build, or no record: false.
bool recorded_run_differs(const std::string& root, const std::string& program, const std::function<bool(const std::string&)>& asked,
                          std::string& why);

// 'lamina manifest': show an output's manifest (with the old stamps it still reads), record a run, check a record.
int run_manifest(int argc, char** argv);

}  // namespace lamina
