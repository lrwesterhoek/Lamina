// A widget tree as JSON, in layout order (tests): what each widget shows and holds (kind, text, tooltip, What's This,
// value, items, enabled, hidden), so a Qt C++ screen can be held to the PySide6 launcher's, widget by widget. The
// test's Python twin (tests/py_lamina_tabs_test.py dump_widget) walks a PySide6 tree the same way.
#pragma once
#include <boost/json.hpp>

class QWidget;

namespace lamina::app {

boost::json::object dump_widget(const QWidget* w);

}  // namespace lamina::app
