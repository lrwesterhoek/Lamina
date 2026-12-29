#include "preset_tables.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>

#include "../runs/runlog.h"

namespace lamina::explore::needs {

const std::vector<Table>& tables() {
    static const std::vector<Table>& t = *new std::vector<Table>{
        {"tree", "Void tree", "The voids inside each void, and the walls between them"},
        {"skeleton", "Caustic skeleton", "The web's walls and filaments, from the initial conditions"},
        {"fold_class", "Fold class", "Void, wall, filament or halo, by the folds of the matter"},
        {"nexus_class", "NEXUS+ class", "Void, wall, filament or node, by the shape of the density"},
        {kFates, "Void fates", "What each void becomes at the run's other snapshots"},
    };
    return t;
}

namespace {
// the words of a list, "all" as every table
std::vector<std::string> split(const std::string& words) {
    std::vector<std::string> out;
    for (const std::string& w : runlog::words(words)) {
        if (w != "all") out.push_back(w);
        else for (const Table& t : tables()) out.push_back(t.name);
    }
    return out;
}
}  // namespace

std::vector<std::string> tables_of(const std::string& words) {
    const std::vector<std::string> list = split(words);
    std::set<std::string> asked(list.begin(), list.end());
    std::vector<std::string> out;
    std::string known;
    for (const Table& t : tables()) {
        if (asked.erase(t.name) > 0) out.push_back(t.name);
        known += std::string(t.name) + ", ";
    }
    if (!asked.empty()) throw std::runtime_error("unknown table '" + *asked.begin() + "' (one of " + known + "or all)");
    return out;
}

bool has(const std::string& words, const std::string& name) {
    const auto w = split(words);
    return std::find(w.begin(), w.end(), name) != w.end();
}

std::string without(const std::string& words, const std::string& name) {
    std::string out;
    for (const std::string& w : split(words))
        if (w != name) out += (out.empty() ? "" : " ") + w;
    return out;
}

std::string label_of(const std::string& need) {
    for (const Table& t : tables())
        if (need == t.name) return t.label;
    if (need == "caustics" || need == "caustic_class") return "Caustic classes";
    if (need == "tessellation") return "Tessellation";
    if (need == "voids") return "Void catalogue";
    std::string s = need;
    std::replace(s.begin(), s.end(), '_', ' ');
    if (!s.empty()) s[0] = char(std::toupper((unsigned char)s[0]));
    return s;
}

}  // namespace lamina::explore::needs
