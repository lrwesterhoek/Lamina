#include "cli.h"

#include <cstdint>

#include <boost/json.hpp>

namespace lamina {

namespace json = boost::json;

namespace {

// an option's kind and its default as JSON, if it is of type T
template <class T>
bool say_as(const std::string& kind, const po::value_semantic& s, const std::type_info& type, json::object& o) {
    if (type != typeid(T)) return false;
    o["kind"] = kind;
    if (const auto* v = dynamic_cast<const Held<T>*>(&s)) o["default"] = json::value_from(v->held);
    return true;
}
template <class T>
bool one_or_more(const std::string& kind, const po::value_semantic& s, const std::type_info& type, json::object& o) {
    return say_as<T>(kind, s, type, o) || say_as<std::vector<T>>(kind + "s", s, type, o);
}

}  // namespace

std::string options_json(const std::string& name, const po::options_description& all) {
    json::array options;
    for (const auto& option : all.options()) {
        const po::value_semantic& s = *option->semantic();
        if (option->description().empty() || option->long_name() == "help") continue;      // (without: the output and hidden options)
        json::object o{{"name", option->long_name()}, {"kind", "text"}, {"default", nullptr}};
        // A switch is told by its taking no value, not by a cast: Boost's library makes it (po::bool_switch), and on macOS a cast
        // does not know the class of an object made there
        if (s.max_tokens() == 0) o["kind"] = "bool", o["default"] = false;
        else if (const auto* typed = dynamic_cast<const po::typed_value_base*>(&s)) {
            const std::type_info& t = typed->value_type();
            one_or_more<int>("int", s, t, o) || one_or_more<int64_t>("int", s, t, o) || one_or_more<uint64_t>("int", s, t, o) ||
                one_or_more<double>("float", s, t, o) || one_or_more<std::string>("text", s, t, o);
        }
        if (const auto* c = dynamic_cast<const Choice*>(&s)) {
            o["kind"] = "choice";
            o["choices"] = json::value_from(c->words);
        }
        o["help"] = option->description();
        options.push_back(std::move(o));
    }
    return json::serialize(json::object{{"command", name}, {"options", std::move(options)}});
}

std::string choice_problem(const po::options_description& all, const po::variables_map& vm) {
    for (const auto& option : all.options()) {
        const auto* c = dynamic_cast<const Choice*>(option->semantic().get());
        if (!c || !vm.count(option->long_name())) continue;
        const std::string& v = vm[option->long_name()].as<std::string>();
        std::string words;
        bool known = v == c->held;
        for (size_t i = 0; i < c->words.size(); ++i) {
            known = known || v == c->words[i];
            words += (i == 0 ? "" : i + 1 < c->words.size() ? ", " : " or ") + c->words[i];
        }
        if (!known) return "--" + option->long_name() + " must be " + words;
    }
    return "";
}

}  // namespace lamina
