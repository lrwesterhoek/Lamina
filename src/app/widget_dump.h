// A widget tree as JSON, in layout order (tests): what each widget shows and holds (kind, text, tooltip, What's This,
// value, items, enabled, hidden, its object name as 'id'), so a screen can be held to its golden file
// (tests/_app_golden.py outline).
#pragma once
#include <boost/json.hpp>

class QWidget;

namespace lamina::app {

boost::json::object dump_widget(const QWidget* w);

}  // namespace lamina::app
