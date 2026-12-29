// Where every control shown in a window stands and what it is, for the test that all of them line up and that buttons of
// one kind look the same (tests/py_lamina_app_look_test.py). Places are those the layouts line up (on macOS a control
// draws a margin around itself, which is not in them), in the window's own points.
#pragma once
#include <boost/json.hpp>

class QString;
class QWidget;

namespace lamina::app::drive {

// {"size": [w, h],
//  "controls": [{"kind", "text", "at": [x, y, w, h], "mid": the middle of its first line, "in": [the boxes and tabs around it],
//                "font": points; with "id", "off": greyed, "cut": its text has less room than it needs, "typed": a menu that is typed
//                into, "main": the blue button, "table": {"row": a row's height, "grid", "striped"}, where they are so}],
//  "forms": [{"in", "label": x, "field": x, "right": where the fields end,
//             "rows": [{"text", "label" and "field": the middles of the two, "x" of the field, "under": it stands under its label,
//                       "off": [whether the label is greyed, whether none of its controls can be used]}]}]}
boost::json::object widget_places(const QWidget* window);

// the layouts brought up to date, as they are for a user a moment later
void lay_out();

// the window drawn into this .png; with LAMINA_PLACES set its places beside it, as .json
bool take_picture(QWidget* window, const QString& png);

}  // namespace lamina::app::drive
