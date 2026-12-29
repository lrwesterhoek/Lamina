// Text: between std::string (UTF-8) and Qt, and printf into a string.
#pragma once
#include <QString>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <string>

namespace lamina::app {

inline QString qs(const std::string& s) { return QString::fromStdString(s); }
inline std::string ss(const QString& s) { return s.toStdString(); }

// a text as it is painted. macOS's letters stand the bar of ρ̄ (U+0304) beside its ρ, an overline (U+0305) over it
inline QString drawn(QString s) {
#ifdef Q_OS_MACOS
    s.replace(QChar(0x304), QChar(0x305));
#endif
    return s;
}

__attribute__((format(printf, 1, 2))) inline std::string fmt(const char* f, ...) {
    va_list a, again;
    va_start(a, f);
    va_copy(again, a);
    std::string out(size_t(std::max(0, std::vsnprintf(nullptr, 0, f, a))), '\0');
    std::vsnprintf(out.data(), out.size() + 1, f, again);
    va_end(again);
    va_end(a);
    return out;
}

}  // namespace lamina::app
