// The app's icon: a small cosmic web, haloes joined by filaments of particles (the launcher's make_icon.py, drawn the
// same way with Qt). Deterministic: its own random numbers, the same on every platform.
#pragma once

#include <QImage>
#include <string>

namespace lamina::app {

QImage draw_icon(int size = 1024);
// lamina-app --make-icon OUT.png [--iconset DIR]: the 1024 px PNG, and DIR/icon_*.png for macOS iconutil. 0 = written.
int make_icon(const std::string& png, const std::string& iconset);

}  // namespace lamina::app
