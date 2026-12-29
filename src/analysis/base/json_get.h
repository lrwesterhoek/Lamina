// A JSON object's value by its key; one that is missing or of another kind is what the caller says ('other').
#pragma once
#include <string>

#include <boost/json.hpp>

namespace lamina::jget {

namespace json = boost::json;

inline double num(const json::object& o, const char* key, double other = 0) {
    const json::value* v = o.if_contains(key);
    return v && v->is_number() ? v->to_number<double>() : other;
}
inline std::string str(const json::object& o, const char* key, const std::string& other = "") {
    const json::value* v = o.if_contains(key);
    return v && v->is_string() ? std::string(v->get_string()) : other;
}
inline bool flag(const json::object& o, const char* key, bool other = false) {
    const json::value* v = o.if_contains(key);
    return v && v->is_bool() ? v->get_bool() : other;
}
inline const json::array* arr(const json::object& o, const char* key) {         // (null: none)
    const json::value* v = o.if_contains(key);
    return v ? v->if_array() : nullptr;
}
inline const json::object* obj(const json::object& o, const char* key) {
    const json::value* v = o.if_contains(key);
    return v ? v->if_object() : nullptr;
}

}  // namespace lamina::jget
