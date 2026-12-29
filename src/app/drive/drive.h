// The tests' drivers of the app: each runs one part of the window as a user would and prints what it reads
// (lamina-app --help-tests).
#pragma once
#include <optional>
#include <string>

#include <boost/json.hpp>

class QAction;
class QKeySequence;
class QWidget;

namespace lamina::app {
class MainWindow;
}  // namespace lamina::app

namespace lamina::app::drive {

namespace json = boost::json;

// ---- each option's driver; what they return is the program's exit code
int dump_runs(MainWindow& w, bool voids);
int dump_running(MainWindow& w);
int run_steps(MainWindow& w, const std::string& path);
int run_queue(MainWindow& w, const std::string& path);
int dump_setup(const std::string& path);
int dump_twin(MainWindow& w, const std::string& path);
int dump_quijote(MainWindow& w, const std::string& path);
int dump_tabs(MainWindow& w, const std::string& path);
int explore_steps(MainWindow& w, const std::string& path);

// ---- what several of them do
// the file's request; none (said why): no JSON object
std::optional<json::object> read_request(const std::string& path);
// the action of the menu bar with this shortcut, as its keys find it: only while it is enabled
QAction* action_of(MainWindow& w, const QKeySequence& keys);
// those keys pressed in the main window; false when nothing takes them
bool press_keys(MainWindow& w, const QKeySequence& keys);
// a key pressed in a widget
void press_key(QWidget* w, int key);
// [{object name: value}, ...]: rows filled in as a user would; a list takes the data of its ticked items, the name of a
// heading to click or {"keys": [Qt's keys]}, a menu an item's data or its text (typed, where one can and it is none of them)
void set_rows(QWidget& in, const json::array& steps);
// "do": [{"tab": page | "click": a button's object name | "set": [rows, set_rows] | "menu": an item of the menu bar | "check": true
// (Check memory, not waited for) | "stop": true | "wait": true (for the job or the check) | "header": a folding group's title, its
// line clicked | "tick": a snapshot, its tick clicked, "typing": {a box: what is being typed in it until then} (the window shown) |
// "preset": ["save" | "delete" | "choose", "grids" | "custom", its name], "answer": to the question that it asks |
// "rename": [a folder, its new name], as a disk that goes or comes back},
// ...]: one after the other; what is there after each
json::array do_steps(MainWindow& w, const json::array& steps);
// a page of the job tabs and the run panel beside it, as they stand
json::object page_state(MainWindow& w, int page);

}  // namespace lamina::app::drive
