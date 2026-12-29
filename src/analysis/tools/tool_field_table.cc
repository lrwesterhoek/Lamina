// lamina field-table [--json]: the field table (src/field_table.h) every reader takes its grids from: each grid file an
// output holds, its components, units and the rules that copy and convert it. '--json' prints the copy Python reads
// (python/dtfelib/field_table.json; tests/py_field_table_test.py checks the two agree).
#include "../grids/fieldset.h"
#include "tools.h"
#include "../../field_table.h"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

namespace lamina {

namespace {

std::string quoted(const char* s) {
    std::string out = "\"";
    for (const char* p = s; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c == '"' || c == '\\') { out += '\\'; out += char(c); }
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
        else out += char(c);   // UTF-8 as it is
    }
    return out + "\"";
}

std::string number(double v) {   // 0.5, 1.0 (a float in Python, as the tables it replaces held)
    char b[32];
    std::snprintf(b, sizeof b, v == std::floor(v) ? "%.1f" : "%.17g", v);
    return b;
}

const char* yes(bool b) { return b ? "true" : "false"; }

void print_json() {
    std::string o = "{\n";
    o += " \"about\": \"the field table of src/field_table.h, as 'lamina field-table --json' prints it; "
         "regenerate this file with that command, never edit it\",\n";
    o += " \"fields\": [\n";
    for (int i = 0; i < fieldtable::kRowCount; ++i) {
        const auto& r = fieldtable::kRows[i];
        o += "  {\"name\": " + quoted(r.name) + ", \"group\": " + quoted(fieldtable::groupName(r.group)) +
             ", \"suffix\": " + quoted(r.suffix) + ", \"ncomp\": " + std::to_string(r.ncomp) +
             ", \"ncomp2d\": " + std::to_string(r.ncomp2d) + ", \"ps_only\": " + yes(r.ps_only) +
             ", \"velocity_exp\": " + (r.velocity_exp < 0 ? std::string("null") : number(r.velocity_exp)) +
             ", \"coarse\": " + quoted(r.coarse) + ", \"from_density\": " + yes(r.from_density) +
             ", \"word\": " + quoted(r.word) + ", \"source\": " + quoted(r.source) + ", \"unit\": " + quoted(r.unit) +
             ", \"label\": " + quoted(r.label) + ", \"diverging\": " + yes(r.diverging) + ", \"log\": " + yes(r.log) +
             "}" + (i + 1 < fieldtable::kRowCount ? "," : "") + "\n";
    }
    o += " ],\n \"extra_options\": {";
    bool first = true;
    for (const auto& [opt, names] : extra_options()) {
        o += std::string(first ? "" : ", ") + quoted(opt.c_str()) + ": [";
        for (size_t k = 0; k < names.size(); ++k) o += (k ? ", " : "") + quoted(names[k].c_str());
        o += "]";
        first = false;
    }
    o += "},\n \"coarse_levels\": [";
    for (size_t k = 0; k < kCoarseLevels.size(); ++k) o += (k ? ", " : "") + std::to_string(kCoarseLevels[k]);
    o += "]\n}\n";
    std::cout << o;
}

void print_text() {
    std::printf("%-22s %-6s %-16s %-6s %-3s %-5s %-5s %-17s %s\n", "field", "group", "file", "comps", "PS",
                "a^exp", "coarse", "asked by", "written by");
    for (const auto& r : fieldtable::kRows) {
        const std::string file = (r.group == fieldtable::kMean || r.group == fieldtable::kExtra ? "a_" : "") +
                                 std::string(r.suffix);
        const std::string comps = std::to_string(r.ncomp) + "/" + std::to_string(r.ncomp2d);
        const std::string ex = r.velocity_exp < 0 ? "-" : number(r.velocity_exp);
        std::printf("%-22s %-6s %-16s %-6s %-3s %-5s %-5s %-17s %s\n", r.name, fieldtable::groupName(r.group),
                    file.c_str(), comps.c_str(), r.ps_only ? "yes" : "", ex.c_str(), *r.coarse ? r.coarse : "-",
                    *r.word ? r.word : "-", r.source);
    }
    std::printf("\ncomps: values a cell in 3D/2D; a^exp: stored in Gadget u-units, km/s = value x a^exp; coarse: the "
                "rule of its 'lamina coarse' copy;\nasked by: the programs' --field word (with _a for the cell "
                "average) or 'lamina meanfield --extra'. Mean and extra files sit beside the velocity grid\n"
                "('<prefix>.a_vel' -> '<prefix>.a_velDivMean', '<prefix>.a_phi').\n");
}

}  // namespace

int run_field_table(int argc, char** argv) {
    bool json = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json") json = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "usage: lamina field-table [--json]\n\nEvery grid file an output holds (the programs' run "
                         "grids, the mean-field grids and extras of 'lamina meanfield'): its file, components, "
                         "units, PS-only, the u-unit exponent and the coarse copy's rule. --json prints the copy "
                         "Python reads (python/dtfelib/field_table.json).\n";
            return 0;
        } else {
            std::cerr << "lamina field-table: unknown argument '" << a << "' (--json, --help)\n";
            return 2;
        }
    }
    if (json) print_json();
    else print_text();
    return 0;
}

}  // namespace lamina
