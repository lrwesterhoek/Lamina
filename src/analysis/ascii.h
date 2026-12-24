// ASCII's own letters, digits and blanks, whatever the computer's language: in a UTF-8 one macOS takes the single bytes of
// "\xC2\xB3" or "\xC3\xA0" for characters of their own, so std::tolower breaks them and std::isspace cuts them in two.
#pragma once
#include <string>

namespace lamina::ascii {

constexpr char lower(char c) { return c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c; }
constexpr char upper(char c) { return c >= 'a' && c <= 'z' ? char(c - 'a' + 'A') : c; }
constexpr bool space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
constexpr bool alnum(char c) { return (lower(c) >= 'a' && lower(c) <= 'z') || (c >= '0' && c <= '9'); }

inline std::string lower(std::string s) {
    for (char& c : s) c = lower(c);
    return s;
}

}  // namespace lamina::ascii
