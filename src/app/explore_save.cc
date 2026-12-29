#include "explore_save.h"

#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QMetaObject>
#include <QPointer>
#include <QProcess>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

#include "../posix_compat.h"

#include "../analysis/ascii.h"
#include "../analysis/explore_data.h"
#include "../analysis/explore_voids.h"
#include "../analysis/jobs.h"
#include "../analysis/json_get.h"
#include "../analysis/util.h"
#include "figure_draw.h"
#include "overlay_style.h"
#include "text.h"
#include "vector_arrows.h"

namespace lamina::app::save {

namespace ex = lamina::explore;

namespace {
std::string suffix_of(const std::string& path) {               // '.png' -> 'png' (lower case), '' without
    const std::string name = std::filesystem::path(path).filename().generic_string();
    const auto k = name.rfind('.');
    return k == std::string::npos || k == 0 ? "" : ascii::lower(name.substr(k + 1));
}
bool is_bool(const json::value& v) { return v.is_bool(); }
std::optional<double> number(const json::value& v) {
    if (v.is_int64()) return double(v.as_int64());
    if (v.is_uint64()) return double(v.as_uint64());
    if (v.is_double()) return v.as_double();
    return std::nullopt;
}
const char* const kSessionKeys[] = {"title_text", "title_for"};
bool session_key(const std::string& k) { return k == kSessionKeys[0] || k == kSessionKeys[1]; }
const std::map<std::string, std::pair<double, double>>& ranges() {
    static const std::map<std::string, std::pair<double, double>> r{
        {"dpi", {kDpiMin, kDpiMax}}, {"width", {0.0, 100000.0}}, {"pad", {0.0, 2.0}}, {"font_scale", {0.5, 3.0}},
        {"flow_width", {0.1, 2.0}}};
    return r;
}
const std::map<std::string, std::vector<std::string>>& choices() {
    static const std::map<std::string, std::vector<std::string>> c{
        {"kind", {"figure", "full"}},          {"format", {"png", "pdf", "svg", "tiff"}},
        {"width_unit", {"in", "px"}},          {"margins", {"tight", "pad", "none"}},
        {"unit", {"mpc", "mpc_h", "cells"}}};
    return c;
}
const std::map<std::string, std::vector<std::string>>& suffixes() {
    static const std::map<std::string, std::vector<std::string>> s{
        {"png", {"png"}}, {"pdf", {"pdf"}}, {"svg", {"svg"}}, {"tiff", {"tif", "tiff"}}};
    return s;
}
json::object preset_changes(const std::string& name) {
    if (name == "publication") return {{"format", "pdf"}, {"dpi", 300}, {"serif", true}};
    if (name == "bare")
        return {{"kind", "full"},          {"margins", "none"}, {"title", false},  {"panel_titles", false},
                {"frame", false},          {"ticks", false},    {"tick_labels", false}, {"axis_names", false},
                {"colorbar", false},       {"colorbar_label", false}, {"arrows", false}, {"voids", false},
                {"critical", false}};
    if (name == "slide") return {{"font_scale", 1.8}};
    return {};
}
const char* const kPresetOrder[] = {"standard", "publication", "bare", "slide"};
const std::map<std::string, std::string> kPresetShort{
    {"standard", "Standard"}, {"publication", "Publication"}, {"bare", "Bare image"}, {"slide", "Slide"}};
}  // namespace

const std::vector<std::array<std::string, 2>> kFormats{
    {"png", "PNG image"}, {"pdf", "PDF, vector"}, {"svg", "SVG, vector"}, {"tiff", "TIFF image"}};
const std::vector<std::array<std::string, 2>> kUnits{{"mpc", "Mpc"}, {"mpc_h", "Mpc/h"}, {"cells", "cells"}};
const std::vector<std::array<std::string, 2>> kMargins{
    {"tight", "Tight crop"}, {"pad", "Tight crop with padding"}, {"none", "None"}};
const std::vector<std::array<std::string, 2>> kPresetNames{
    {"standard", "Standard"},
    {"publication", "Publication: vector PDF, 300 dpi"},
    {"bare", "Bare image: the map alone, full resolution"},
    {"slide", "Slide: large fonts"}};

// ------------------------------------------------------------------------------------------------- the options
json::object defaults() {
    return {{"kind", "figure"},   {"format", "png"},     {"dpi", 200},           {"match_data", false},
            {"width", 0.0},       {"width_unit", "in"},  {"margins", "tight"},   {"pad", 0.1},
            {"font_scale", 1.0},  {"serif", false},      {"transparent", false}, {"title", true},
            {"panel_titles", true}, {"frame", true},     {"ticks", true},        {"tick_labels", true},
            {"axis_names", true}, {"units", true},       {"unit", "mpc"},        {"colorbar", true},
            {"colorbar_label", true}, {"arrows", true},  {"voids", true},        {"critical", true},
            {"flow_width", 0.5},  {"title_overlays", false}};
}

json::object options(const json::value& d) {
    json::object out = defaults();
    if (!d.is_object()) return out;
    for (const auto& kv : d.as_object()) {
        const std::string k(kv.key());
        const json::value& v = kv.value();
        if (session_key(k)) {
            out[k] = v.is_string() ? json::value(v.as_string()) : json::value("");
            continue;
        }
        if (!out.contains(k)) continue;
        const json::value& dv = out.at(k);
        if (dv.is_bool()) {
            if (is_bool(v)) out[k] = v.as_bool();
        } else if (dv.is_int64() || dv.is_double()) {
            const auto x = number(v);
            if (x && std::isfinite(*x)) {
                double c = *x;
                if (auto r = ranges().find(k); r != ranges().end()) c = std::min(std::max(c, r->second.first), r->second.second);
                if (dv.is_int64()) out[k] = int64_t(c);        // int(): toward zero
                else out[k] = c;
            }
        } else if (v.is_string()) {
            const std::string s(v.as_string());
            const auto c = choices().find(k);
            if (c == choices().end() || std::find(c->second.begin(), c->second.end(), s) != c->second.end()) out[k] = s;
        }
    }
    return out;
}

json::object persistent(const json::object& o) {
    json::object out;
    for (const auto& kv : options(o))
        if (!session_key(std::string(kv.key()))) out[kv.key()] = kv.value();
    return out;
}

std::string dumps(const json::object& o) {
    const json::object p = persistent(o);
    std::vector<std::string> keys;
    for (const auto& kv : p) keys.emplace_back(kv.key());
    std::sort(keys.begin(), keys.end());
    json::object sorted;
    for (const auto& k : keys) sorted[k] = p.at(k);
    return py_json_dumps(sorted);
}

json::object loads(const std::string& raw) {
    if (raw.empty()) return options();
    boost::system::error_code ec;
    const json::value v = parse_json(raw, ec);
    return options(ec || !v.is_object() ? json::value(json::object()) : v);
}

json::object preset(const std::string& name, const json::object* keep) {
    json::object d = defaults();
    for (const auto& kv : preset_changes(name)) d[kv.key()] = kv.value();
    json::object out = options(d);
    if (keep)
        for (const char* k : kSessionKeys)
            if (const json::value* v = keep->if_contains(k); v && v->is_string() && !v->as_string().empty()) out[k] = *v;
    return out;
}

std::string which_preset(const json::object& o) {
    const json::object mine = persistent(o);
    for (const char* n : kPresetOrder)
        if (persistent(preset(n)) == mine) return n;
    return "";
}

bool writes_pixels(const json::object& opts) {
    const json::object o = options(opts);
    return o.at("kind").as_string() == "full" ||
           (o.at("margins").as_string() == "none" && o.at("match_data").as_bool() && !(o.at("width").as_double() > 0));
}

std::string describe(const json::object& opts) {
    const json::object o = options(opts);
    const std::string p = which_preset(o);
    const std::string name = p.empty() ? "Custom" : kPresetShort.at(p);
    std::string f(o.at("format").as_string());
    for (char& c : f) c = char(std::toupper(static_cast<unsigned char>(c)));
    if (writes_pixels(o)) return name + ": " + f + " at full resolution";
    const std::string res = o.at("match_data").as_bool() ? "dpi matched to the data"
                                                          : std::to_string(o.at("dpi").as_int64()) + " dpi";
    if (f != "PDF" && f != "SVG") return name + ": " + f + ", " + res;
    return name + ": " + f + " (vector), " + res + " for the map";
}

std::string title_text(const json::object& o, const std::string& autot, const std::string& shown) {
    std::string t;
    if (const json::value* v = o.if_contains("title_text"); v && v->is_string()) t = std::string(v->as_string());
    const auto a = t.find_first_not_of(" \t\n"), b = t.find_last_not_of(" \t\n");
    t = a == std::string::npos ? "" : t.substr(a, b - a + 1);
    std::string forr = autot;
    if (const json::value* v = o.if_contains("title_for"); v && v->is_string()) forr = std::string(v->as_string());
    return !t.empty() && forr == autot ? t : shown;
}

std::string format_of(const std::string& path, const std::string& fallback) {
    const std::string suf = suffix_of(path);
    for (const auto& [f, sfx] : suffixes())
        if (std::find(sfx.begin(), sfx.end(), suf) != sfx.end()) return f;
    return fallback;
}

std::string with_format(const std::string& path, const std::string& fmt_) {
    const std::string suf = suffix_of(path);
    if (suf == "npy" || suf == "csv") return path;
    for (const auto& [f, sfx] : suffixes())
        if (std::find(sfx.begin(), sfx.end(), suf) != sfx.end()) return path;
    return path + "." + suffixes().at(fmt_)[0];
}

std::vector<std::pair<std::string, std::string>> file_filters() {
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& [f, words] : kFormats) {
        std::string pats;
        for (const auto& s : suffixes().at(f)) pats += (pats.empty() ? "" : " ") + std::string("*.") + s;
        out.emplace_back(f, words + " (" + pats + ")");
    }
    return out;
}

// ------------------------------------------------------------------------------------------------- file names
std::string piece(const std::string& text) {
    auto ok = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
               c == '+' || c == '-';
    };
    std::string s;
    bool run = false;
    for (char c : text) {
        if (ok(c)) {
            s += c;
            run = false;
        } else if (!run) {
            s += '-';
            run = true;
        }
    }
    const auto a = s.find_first_not_of("-.");
    if (a == std::string::npos) return "";
    const auto b = s.find_last_not_of("-.");
    return s.substr(a, b - a + 1);
}

std::string num(double v, int decimals) {
    std::string s = fmt("%.*f", decimals, v);
    if (std::strtod(s.c_str(), nullptr) == 0 && !s.empty() && s[0] == '-') s = s.substr(1);
    return s;
}

std::string at_redshift(double z) { return "z = " + num(z); }

std::array<std::string, 4> output_pieces(const ex::OutputSet& o) {
    std::string when;
    if (o.redshift) when = "z" + num(*o.redshift);
    else if (o.snap) when = fmt("snap%03lld", (long long)*o.snap);
    const std::string sim = o.sim.empty() ? std::filesystem::path(o.dir).filename().generic_string() : o.sim;
    return {piece(sim), when, piece(o.prefix), "grid" + std::to_string(o.n)};
}

namespace {
std::string name_piece(const ex::OutputSet& o, const std::string& field_, const std::string& component) {
    std::string field = field_;
    if (field == "scalar") {
        const std::string ds = o.scalar_dataset();
        if (!ds.empty()) field = ds;
    }
    std::vector<std::string> parts{field};
    if (component != "value" && !component.empty()) parts.push_back(component);
    std::string out;
    for (const auto& p : parts) {
        const std::string q = piece(p);
        if (!q.empty()) out += (out.empty() ? "" : "-") + q;
    }
    return out;
}
std::string family_piece(const std::string& fam) {
    return fam == "mean" ? "mean-field" : fam == "stream" ? "stream-average" : fam;
}
std::string smooth_piece(double smooth_mpc, bool box, double cell, bool smooth3d) {
    if (!(smooth_mpc > 0)) return "smooth0";
    const double s = box ? smooth_mpc : smooth_mpc / std::max(cell, 1e-300);     // in Mpc (choice 21), else cells
    return fmt("smooth%g", s) + (box ? "Mpc" : "") + (smooth3d ? "-3D" : "");
}
std::string join(const std::vector<std::string>& ps) {
    std::string out;
    for (const auto& p : ps)
        if (!p.empty()) out += (out.empty() ? "" : "_") + p;
    return out;
}
const char kAxes[] = "xyz";
}  // namespace

std::string field_piece(const ex::OutputSet& o, const std::string& field, const std::string& component,
                        const std::string& gradient) {
    const std::string fam = o.gradient_family(field, gradient);
    const bool ps = !fam.empty() && o.is_ps();
    return name_piece(o, field, component) + (ps ? "-" + family_piece(fam) : "");
}

std::string map_stem(const MapName& m) {
    const ex::OutputSet& o = *m.out;
    const auto [sim, when, prefix, grid] = output_pieces(o);
    std::vector<std::string> versus, scale{m.log ? "log" : "lin"};
    if (m.other) {
        const auto [bsim, bwhen, bprefix, bgrid] = output_pieces(*m.other);
        versus.push_back(m.compare_mode == "diff" ? "minus" : "log-ratio-to");
        if (bsim != sim) versus.push_back(bsim);
        if (bwhen != when) versus.push_back(bwhen);
        versus.push_back(bprefix);
        if (bgrid != grid) versus.push_back(bgrid);
        scale.clear();
    }
    std::vector<std::string> place;
    const double cell = o.box ? o.length()[0] / double(o.n) : 1.0;
    if (o.dim == 3) {
        const int axis = m.axis;
        std::array<int, 2> rest{};
        for (int a = 0, k = 0; a < 3; a++)
            if (a != axis) rest[size_t(k++)] = a;
        place.push_back(std::string(1, kAxes[rest[0]]) + kAxes[rest[1]] + "-plane");
        if (o.box) {
            const int64_t n = m.other ? std::min(o.n, m.other->n) : o.n;       // (a comparison's cells: the coarser grid's)
            const double pos = o.lo()[size_t(axis)] + (double(m.index * n / o.n) + 0.5) * o.length()[size_t(axis)] / double(n);
            place.push_back(std::string(1, kAxes[axis]) + num(pos) + "Mpc");
        } else {
            place.push_back(std::string(1, kAxes[axis]) + "-cell" + std::to_string(m.index));
        }
        if (m.thickness > 1) place.push_back("slab" + std::to_string(m.thickness));
    }
    std::string field = field_piece(o, m.field, m.component, m.gradient);
    if (m.hires) {                                // explore_save.map_stem: the hi-res plane's place and points
        const auto& h = *m.hires;
        place = {std::string(1, kAxes[h.rest[0]]) + kAxes[h.rest[1]] + "-plane",
                 std::string(1, kAxes[h.axis]) + num(h.center) + "Mpc", h.piece};
        const bool fam = !o.gradient_family(m.field, m.gradient).empty() && o.is_ps();
        field = name_piece(o, m.field, m.component) + (fam ? "-" + family_piece("stream") : "");   // point values
    }
    if (m.zoom) {
        const auto& z = *m.zoom;
        place.push_back("zoom-" + std::string(1, kAxes[z.rest[0]]) + num(z.lo[0]) + "to" + num(z.hi[0]) + "-" +
                        std::string(1, kAxes[z.rest[1]]) + num(z.lo[1]) + "to" + num(z.hi[1]) +
                        (o.box ? "Mpc" : "cells"));
        place.push_back(std::to_string(z.n0) + "pts" + (z.exact ? "-exact" : ""));
        const bool ps = !z.family.empty() && o.is_ps();
        field = name_piece(o, m.field, m.component) + (ps ? "-" + family_piece(z.family) : "");
    }
    std::vector<std::string> all{sim, field, when, prefix};
    all.insert(all.end(), versus.begin(), versus.end());
    all.push_back(grid);
    all.insert(all.end(), place.begin(), place.end());
    all.push_back(m.zoom ? std::string() : smooth_piece(m.smooth_mpc, bool(o.box), cell, m.smooth3d && !m.hires));
    all.insert(all.end(), scale.begin(), scale.end());
    for (const auto& v : m.overlays) all.push_back(piece(v));
    return join(all);
}

std::string view3d_stem(const MapName& m, int detail) {
    const ex::OutputSet& o = *m.out;
    const auto [sim, when, prefix, grid] = output_pieces(o);
    const double cell = o.box ? o.length()[0] / double(o.n) : 1.0;
    if (!m.preset.empty()) {
        std::vector<std::string> all{sim, piece(m.preset[0]), when, prefix, grid, "3D", "detail" + std::to_string(detail)};
        for (size_t k = 1; k < m.preset.size(); k++) all.push_back(piece(m.preset[k]));
        return join(all);
    }
    std::vector<std::string> all{sim, field_piece(o, m.field, m.component, m.gradient), when, prefix, grid,
                                 detail > 0 ? "3D-volume" : "3D-planes",
                                 detail > 0 ? "detail" + std::to_string(detail)
                                            : smooth_piece(m.smooth_mpc, bool(o.box), cell, m.smooth3d),
                                 m.log ? "log" : "lin"};
    for (const auto& v : m.overlays) all.push_back(piece(v));
    return join(all);
}

std::string grid_stem(const GridName& g) {
    std::vector<const MapName*> ps;
    for (const auto& p : g.panels)
        if (p && p->out) ps.push_back(&*p);
    if (ps.empty()) return "figure-grid";
    auto shared = [](const std::vector<std::string>& v) { return std::all_of(v.begin(), v.end(), [&](const std::string& x) { return x == v[0]; }) ? v[0] : std::string(); };
    std::array<std::vector<std::string>, 4> named;
    std::vector<std::string> names, fams, scales;
    bool any_ps = false, all3 = true, boxed = true;
    for (const MapName* p : ps) {
        const auto pc = output_pieces(*p->out);
        for (size_t i = 0; i < 4; i++) named[i].push_back(pc[i]);
        names.push_back(name_piece(*p->out, p->field, p->component));
        fams.push_back(p->out->gradient_family(p->field, g.gradient));
        scales.push_back(p->log ? "log" : "lin");
        any_ps = any_ps || p->out->is_ps();
        all3 = all3 && p->out->dim == 3;
        boxed = boxed && bool(p->out->box);
    }
    std::string field = shared(names);
    const std::string fam = shared(fams);
    if (!field.empty() && !fam.empty() && any_ps) field += "-" + family_piece(fam);
    std::vector<std::string> place;
    std::array<int, 2> rest{0, 1};
    if (all3) {
        for (int a = 0, k = 0; a < 3; a++)
            if (a != g.axis) rest[size_t(k++)] = a;
        place.push_back(std::string(1, kAxes[rest[0]]) + kAxes[rest[1]] + "-plane");
        if (g.about.empty() || g.after_first)
            place.push_back(boxed ? std::string(1, kAxes[g.axis]) + num(g.position) + "Mpc"
                                  : std::string(1, kAxes[g.axis]) + std::to_string(int(std::lround(100 * g.rel))) + "pct");
    }
    const ex::OutputSet& first = *ps[0]->out;
    const double cell = first.box ? first.length()[0] / double(first.n) : 1.0;
    if (g.part) {                                 // (in Mpc in boxes of one size, else in hundredths of the box)
        const bool one = boxed && std::all_of(ps.begin(), ps.end(), [&](const MapName* p) { return p->out->length() == first.length(); });
        std::string at = "zoom";
        for (size_t j = 0; j < 2; j++) {
            const double from = one ? first.lo()[size_t(rest[j])] : 0, size = one ? first.length()[size_t(rest[j])] : 100;
            at += "-" + std::string(1, kAxes[rest[j]]) + num(from + (*g.part)[2 * j] * size) + "to" + num(from + (*g.part)[2 * j + 1] * size);
        }
        place.push_back(at + (one ? "Mpc" : "pct"));
    }
    for (const MapName* p : ps)
        if (p->thickness > 1) {                   // (as thick in Mpc in every panel, not in cells)
            place.push_back("slab" + (p->out->box ? num(double(p->thickness) * p->out->cell(g.axis)) + "Mpc"
                                                  : std::to_string(p->thickness)));
            break;
        }
    const auto of = [&](size_t i) { return g.after_first ? named[i][0] : shared(named[i]); };
    std::vector<std::string> all{of(0), field, of(1), of(2), of(3),
                                 g.about.empty() ? "figure-grid-" + std::to_string(g.rows) + "x" + std::to_string(g.cols) : g.about};
    all.insert(all.end(), place.begin(), place.end());
    all.push_back(smooth_piece(g.smooth_mpc, bool(first.box), cell, g.smooth3d));
    all.push_back(shared(scales));
    if (g.contours) all.push_back("contours");
    return join(all);
}

// ------------------------------------------------------------------------------------------------- .npy
namespace {
void npy(const std::string& path, const char* descr, const std::string& shape, const void* data, size_t bytes) {
    std::string head = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
    const size_t base = 10;                                     // magic (6) + version (2) + header length (2)
    size_t total = base + head.size() + 1;
    head.append((64 - total % 64) % 64, ' ');
    head += '\n';
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    const char magic[] = "\x93NUMPY\x01\x00";
    f.write(magic, 8);
    const uint16_t n = uint16_t(head.size());
    const unsigned char len[2] = {static_cast<unsigned char>(n & 0xff), static_cast<unsigned char>(n >> 8)};
    f.write(reinterpret_cast<const char*>(len), 2);
    f.write(head.data(), std::streamsize(head.size()));
    f.write(static_cast<const char*>(data), std::streamsize(bytes));
    if (!f) throw std::runtime_error("cannot write " + path);
}
}  // namespace

void write_npy(const std::string& path, const std::vector<double>& v, int64_t rows, int64_t cols) {
    if (int64_t(v.size()) != rows * cols) throw std::invalid_argument("write_npy: size");
    npy(path, "<f8", "(" + std::to_string(rows) + ", " + std::to_string(cols) + ")", v.data(), v.size() * 8);
}

void write_npy_rgb(const std::string& path, const std::vector<uint8_t>& rgb, int64_t h, int64_t w) {
    if (int64_t(rgb.size()) != h * w * 3) throw std::invalid_argument("write_npy_rgb: size");
    npy(path, "|u1", "(" + std::to_string(h) + ", " + std::to_string(w) + ", 3)", rgb.data(), rgb.size());
}

// ------------------------------------------------------------------------------------------------- overlays
namespace {
json::array rgb_of(const QColor& c) { return {c.redF(), c.greenF(), c.blueF()}; }
}  // namespace

json::array contours_json(const std::vector<ContourLayer>& layers, const std::vector<double>& levels, const Frame& f,
                          const std::optional<std::array<double, 4>>&) {
    json::array out;
    for (size_t k = 0; k < layers.size(); k++) {
        const ContourLayer& L = layers[k];
        json::array lines, cur;
        for (int i = 0; i < L.path.elementCount(); i++) {
            const auto e = L.path.elementAt(i);
            if (e.isMoveTo()) {
                if (cur.size() >= 2) lines.push_back(cur);
                cur = json::array();
            }
            cur.push_back(json::array{f.x(e.x), f.y(e.y)});
        }
        if (cur.size() >= 2) lines.push_back(cur);
        out.push_back(json::object{{"colour", rgb_of(L.colour)},
                                   {"width", L.width_pt},
                                   {"dashed", L.dashed},
                                   {"level", k < levels.size() && std::isfinite(levels[k]) ? json::value(levels[k]) : json::value(nullptr)},
                                   {"lines", lines}});
    }
    return out;
}

json::array labels_json(const std::vector<ContourLabel>& labels, const Frame& f, bool log) {
    json::array out;
    for (const auto& l : labels) {
        std::string text = ss(l.text);
        if (log && std::isfinite(l.level)) {
            char b[64];
            std::snprintf(b, sizeof b, "%.3g", l.level == 0 ? 0.0 : l.level);
            text = b;
        }
        out.push_back(json::object{{"x", f.x(l.x)}, {"y", f.y(l.y)}, {"angle", -l.angle}, {"text", text},
                                   {"colour", rgb_of(l.colour)}});
    }
    return out;
}

json::object vectors_json(const ArrowLayer& a, const Frame& f) {
    const double side = std::abs(f.sx()), up = f.sy() < 0 ? -1.0 : 1.0;      // (a block's side counts the rows' cells)
    json::array x, y, u, v, colours;
    for (size_t k = 0; k < a.x.size(); k++) {
        x.push_back(f.x(a.x[k]));
        y.push_back(f.y(a.y[k]));
        u.push_back(a.dx[k] * a.length * a.spacing * side);
        v.push_back(-a.dy[k] * a.length * a.spacing * side * up);
        colours.push_back(int64_t(a.colours[k] & 0xffffff));
    }
    json::object o{{"x", x}, {"y", y}, {"u", u}, {"v", v}, {"colours", colours}, {"shaft", kVectorShaft * a.spacing * side}};
    if (!a.clip.isNull())
        o["clip"] = json::array{f.x(a.clip.left()), f.x(a.clip.right()), f.y(a.clip.bottom()), f.y(a.clip.top())};
    return o;
}

json::object arrows_json(const ArrowLayer& a, const Frame& f) {
    const double side = std::min(f.sx(), f.sy());              // (the same along both axes: a velocity keeps its direction)
    json::array x, y, u, v;
    for (size_t k = 0; k < a.x.size(); k++) {
        const double ex = a.dx[k] * a.length * a.spacing, ey = a.dy[k] * a.length * a.spacing;
        x.push_back(f.x(a.x[k]));
        y.push_back(f.y(a.y[k]));
        u.push_back(ex * side);
        v.push_back(-ey * side);
    }
    json::object o{{"x", x}, {"y", y}, {"u", u}, {"v", v}, {"key", nullptr}};
    if (a.key_speed > 0 && a.key_length > 0)
        o["key"] = json::object{{"length", a.key_length * a.length * a.spacing * side},
                                {"text", ss(QString::number(a.key_speed, 'g', 6) + " " + a.unit)}};
    return o;
}

json::object voids_json(const VoidLayer& v, const Frame& f) {
    auto ring = [&](const VoidLayer::Ring& r) {
        const auto e = ex::scale_ellipse(r.rx, r.ry, -r.angle, f.sx(), f.sy());
        json::array to{f.x(r.x), f.y(r.y), e[0], e[1], e[2], r.dashed};
        if (r.width != 1 || r.dark) to.push_back(r.width), to.push_back(r.dark);
        return to;
    };
    json::array rings, marks, regions, points;
    for (const auto& r : v.outlines) rings.push_back(ring(r));
    for (const auto& r : v.regions) regions.push_back(ring(r));
    for (const auto& d : v.marks) marks.push_back(json::array{f.x(d.x), f.y(d.y), d.own});
    for (const auto& d : v.points) points.push_back(json::array{f.x(d.x), f.y(d.y), d.own});
    return {{"rings", rings}, {"marks", marks}, {"regions", regions}, {"points", points}};
}

json::array critical_json(const CritLayer& c, const Frame& f) {
    json::array out;
    for (const auto& p : c.points) out.push_back(json::array{f.x(p.x), f.y(p.y), p.kind, p.own});
    return out;
}

json::object flow_json(const FlowLayer& fl, const Frame& f) {
    const double W = f.ext[1] - f.ext[0], H = f.ext[3] - f.ext[2];
    auto X = [&](double fx) { return f.ext[0] + fx * W; };
    auto Y = [&](double fy) { return f.ext[3] - fy * H; };
    json::array groups, heads, dots;
    for (const auto& g : fl.groups) {
        json::array segs;
        for (const QLineF& s : g.segs) segs.push_back(json::array{X(s.x1()), Y(s.y1()), X(s.x2()), Y(s.y2())});
        groups.push_back(json::object{{"alpha", g.alpha}, {"colour", rgb_of(g.colour)}, {"segs", segs}});
    }
    for (const auto& h : fl.heads) heads.push_back(json::array{X(h[0]), Y(h[1]), h[2] * W, -h[3] * H, h[4] * W});
    for (const QPointF& d : fl.dots) dots.push_back(json::array{X(d.x()), Y(d.y())});
    json::object o{{"groups", groups}, {"heads", heads}, {"dots", dots}, {"key", nullptr}};
    if (fl.width != 1) o["width"] = fl.width;
    if (!fl.key_label.isEmpty()) {
        json::array lut;
        for (uint8_t b : fl.key_lut) lut.push_back(int(b));
        o["key"] = json::object{{"label", ss(fl.key_label)}, {"lo", ss(fl.key_lo)}, {"hi", ss(fl.key_hi)}, {"lut", lut}};
    }
    return o;
}

json::object style_json() {
    const auto pair = [](const look::Dash& d) { return json::array{d[0], d[1]}; };
    const auto size = [](const look::Size& s) { return json::array{s.own, s.other}; };
    json::array kinds;
    for (const auto& k : look::kCritical) kinds.push_back(json::array{std::string(1, k.marker), json::array{k.rgb[0], k.rgb[1], k.rgb[2]}});
    return {{"amber", json::array{look::kAmber[0], look::kAmber[1], look::kAmber[2]}},
            {"dash", pair(look::kDash)},
            {"dots", pair(look::kDots)},
            {"critical", kinds},
            {"critical_size", size(look::kCriticalPt)},
            {"extremum_size", size(look::kExtremumPt)},
            {"centre_size", look::kCentrePt}};
}

json::object marks_json(const MarkLayer& m, const Frame& f) {
    const double W = f.ext[1] - f.ext[0], H = f.ext[3] - f.ext[2];
    auto X = [&](double fx) { return f.ext[0] + fx * W; };
    auto Y = [&](double fy) { return f.ext[3] - fy * H; };
    json::array lines, dots, key;
    for (const auto& l : m.lines) {
        json::array segs;
        for (const QLineF& s : l.segs) segs.push_back(json::array{X(s.x1()), Y(s.y1()), X(s.x2()), Y(s.y2())});
        lines.push_back(json::object{{"colour", rgb_of(l.colour)}, {"width", l.width_pt}, {"dashed", l.dashed}, {"edge", l.edge}, {"segs", segs}});
    }
    for (const auto& d : m.dots) {
        json::array at;
        for (const QPointF& q : d.at) at.push_back(json::array{X(q.x()), Y(q.y())});
        dots.push_back(json::object{{"colour", rgb_of(d.colour)}, {"size", d.size_pt}, {"shape", std::string(1, d.shape)}, {"at", at}});
    }
    for (const auto& k : m.key) key.push_back(json::array{rgb_of(k.colour), std::string(1, k.shape), ss(k.text), k.length * W});
    return {{"lines", lines}, {"dots", dots}, {"key", key}};
}

// ------------------------------------------------------------------------------------------------- values
std::string save_values(const std::string& path, const std::vector<double>& plane, int64_t n0, int64_t n1,
                        const std::array<double, 2>& lo, const std::array<double, 2>& hi,
                        const std::array<std::string, 2>& names, const std::string& unit) {
    std::vector<double> values(size_t(n0 * n1));                 // [iy, ix], the origin at the bottom
#pragma omp parallel for schedule(static) if (n0 * n1 >= 65536)
    for (int64_t iy = 0; iy < n1; iy++)
        for (int64_t ix = 0; ix < n0; ix++) values[size_t(iy * n0 + ix)] = plane[size_t(ix * n1 + iy)];
    if (suffix_of(path) == "npy") {
        write_npy(path, values, n1, n0);
        return path;
    }
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    auto g = [](char* b, size_t n, double v) -> size_t {
        if (std::isnan(v)) return size_t(std::snprintf(b, n, "nan"));
        if (std::isinf(v)) return size_t(std::snprintf(b, n, v > 0 ? "inf" : "-inf"));
        return size_t(std::snprintf(b, n, "%.8g", v));
    };
    f << names[0] << "_" << unit << "," << names[1] << "_" << unit << ",value\n";
    char one[64];
    std::vector<std::string> xs;                                 // the columns' x, each row's beginning
    for (int64_t ix = 0; ix < n0; ix++)
        xs.emplace_back(one, g(one, sizeof one, lo[0] + (double(ix) + 0.5) / double(n0) * (hi[0] - lo[0])));
    std::vector<std::string> rows(64);                           // the rows made side by side, a block at a time
    for (int64_t i0 = 0; i0 < n1; i0 += int64_t(rows.size())) {
        const int64_t m = std::min<int64_t>(int64_t(rows.size()), n1 - i0);
#pragma omp parallel for schedule(dynamic, 1) if (n0 * n1 >= 65536)
        for (int64_t k = 0; k < m; k++) {
            const int64_t iy = i0 + k;
            char b[64];
            const std::string y(b, g(b, sizeof b, lo[1] + (double(iy) + 0.5) / double(n1) * (hi[1] - lo[1])));
            std::string& t = rows[size_t(k)];
            t.clear();
            for (int64_t ix = 0; ix < n0; ix++) {
                t.append(xs[size_t(ix)]).append(1, ',').append(y).append(1, ',');
                t.append(b, g(b, sizeof b, values[size_t(iy * n0 + ix)])).append(1, '\n');
            }
        }
        for (int64_t k = 0; k < m; k++) f.write(rows[size_t(k)].data(), std::streamsize(rows[size_t(k)].size()));
    }
    if (!f) throw std::runtime_error("cannot write " + path);
    return path;
}

// ------------------------------------------------------------------------------------------------- the dialog
OptionsDialog::OptionsDialog(QWidget* parent, const json::object& opts, const Context& ctx, bool can_save)
    : QDialog(parent), ctx_(ctx), opened_(save::options(opts)) {
    setLocale(QLocale::c());
    setWindowTitle("Save options");
    auto* v = new QVBoxLayout(this);
    // the preset row
    auto* first = new QWidget;
    auto* top = new QHBoxLayout(first);
    top->setContentsMargins(0, 0, 0, 0);
    top->addWidget(new QLabel("Preset:"));
    preset_ = new QComboBox;
    for (const auto& [key, text] : kPresetNames) preset_->addItem(qs(text), qs(key));
    top->addWidget(preset_, 1);
    v->addWidget(first);
    auto* cols = new QHBoxLayout;
    v->addLayout(cols);
    auto* left = new QVBoxLayout;
    auto* right = new QVBoxLayout;
    cols->addLayout(left, 1);
    cols->addLayout(right, 1);

    // Picture
    auto* pic = new QGroupBox("Picture");
    auto* pv = new QVBoxLayout(pic);
    kind_figure_ = new QRadioButton("Figure: with title, axes and colour bar");
    const std::string size = ctx_.pixels ? fmt(" (%lld × %lld px)", (long long)ctx_.pixels->first,
                                                (long long)ctx_.pixels->second)
                                          : "";
    kind_full_ = new QRadioButton(qs(std::string("Full resolution: ") + (ctx_.grid ? "the panels" : "the map") +
                                     " alone" + size));
    auto* grp = new QButtonGroup(this);
    grp->addButton(kind_figure_);
    grp->addButton(kind_full_);
    pv->addWidget(kind_figure_);
    pv->addWidget(kind_full_);
    auto* form = new QFormLayout;
    pv->addLayout(form);
    format_ = new QComboBox;
    for (const auto& [f, t] : kFormats) format_->addItem(qs(t), qs(f));
    format_->setToolTip("The file name's ending decides");
    form->addRow("Format", format_);
    auto* drow = new QHBoxLayout;
    dpi_ = new QSpinBox;
    dpi_->setRange(kDpiMin, kDpiMax);
    dpi_->setSuffix(" dpi");
    drow->addWidget(dpi_);
    match_ = new QCheckBox("match the data");
    match_->setToolTip("One image pixel per data pixel");
    drow->addWidget(match_);
    drow->addStretch(1);
    form->addRow("Resolution", drow);
    auto* wrow = new QHBoxLayout;
    width_ = new QDoubleSpinBox;
    width_->setRange(0.0, 100000.0);
    width_->setDecimals(2);
    width_->setSpecialValueText("as laid out");
    wrow->addWidget(width_, 1);
    width_unit_ = new QComboBox;
    width_unit_->addItem("inches", "in");
    width_unit_->addItem("pixels", "px");
    wrow->addWidget(width_unit_);
    form->addRow("Width", wrow);
    auto* mrow = new QHBoxLayout;
    margins_ = new QComboBox;
    for (const auto& [m, t] : kMargins) margins_->addItem(qs(t), qs(m));
    mrow->addWidget(margins_, 1);
    pad_ = new QDoubleSpinBox;
    pad_->setRange(0.0, 2.0);
    pad_->setSingleStep(0.05);
    pad_->setSuffix(" in");
    mrow->addWidget(pad_);
    form->addRow("Margins", mrow);
    font_scale_ = new QSpinBox;
    font_scale_->setRange(50, 300);
    font_scale_->setSingleStep(10);
    font_scale_->setSuffix(" %");
    form->addRow("Font size", font_scale_);
    serif_ = new QCheckBox("Serif text");
    pv->addWidget(serif_);
    transparent_ = new QCheckBox("Transparent background");
    pv->addWidget(transparent_);
    left->addWidget(pic);

    // Colour bar and overlays
    auto* ov = new QGroupBox("Colour bar and overlays");
    auto* ol = new QVBoxLayout(ov);
    colorbar_ = new QCheckBox("Colour bar");
    colorbar_label_ = new QCheckBox("label");
    auto* crow = new QHBoxLayout;
    crow->addWidget(colorbar_);
    crow->addWidget(colorbar_label_);
    crow->addStretch(1);
    ol->addLayout(crow);
    arrows_ = new QCheckBox("Arrows and flow lines");
    voids_ = new QCheckBox("Void outlines");
    critical_ = new QCheckBox("Critical points");
    ol->addWidget(arrows_);
    auto* fw = new QWidget;
    auto* fwrow = new QHBoxLayout(fw);
    fwrow->setContentsMargins(0, 0, 0, 0);
    fwrow->addSpacing(20);
    fwrow->addWidget(new QLabel("Flow line width"));
    flow_width_ = new QSpinBox;
    flow_width_->setRange(10, 200);
    flow_width_->setSingleStep(10);
    flow_width_->setSuffix(" %");
    flow_width_->setToolTip("Of the width on screen");
    fwrow->addWidget(flow_width_);
    fwrow->addStretch(1);
    ol->addWidget(fw);
    ol->addWidget(voids_);
    ol->addWidget(critical_);
    left->addStretch(1);

    // Title
    auto* tg = new QGroupBox("Title");
    auto* tl = new QVBoxLayout(tg);
    title_ = new QCheckBox("Title");
    tl->addWidget(title_);
    title_edit_ = new QLineEdit;
    title_edit_->setPlaceholderText(ctx_.auto_title.empty() ? QString("the map's own title") : qs(ctx_.auto_title));
    title_edit_->setToolTip("For this picture only");
    {
        const std::string tt = jget::str(opened_, "title_text");
        if (!tt.empty() && jget::str(opened_, "title_for", ctx_.auto_title) == ctx_.auto_title) title_edit_->setText(qs(tt));
    }
    tl->addWidget(title_edit_);
    title_overlays_ = new QCheckBox("Name the overlays");
    tl->addWidget(title_overlays_);
    panel_titles_ = new QCheckBox("Panel titles");
    tl->addWidget(panel_titles_);
    right->addWidget(tg);

    // Axes
    auto* ag = new QGroupBox("Axes");
    auto* al = new QVBoxLayout(ag);
    auto* arow = new QHBoxLayout;
    frame_ = new QCheckBox("Frame");
    ticks_ = new QCheckBox("Ticks");
    tick_labels_ = new QCheckBox("Tick labels");
    for (QWidget* w : {static_cast<QWidget*>(frame_), static_cast<QWidget*>(ticks_), static_cast<QWidget*>(tick_labels_)})
        arow->addWidget(w);
    arow->addStretch(1);
    al->addLayout(arow);
    auto* nrow = new QHBoxLayout;
    axis_names_ = new QCheckBox("Axis names");
    units_ = new QCheckBox("with the unit");
    nrow->addWidget(axis_names_);
    nrow->addWidget(units_);
    nrow->addStretch(1);
    al->addLayout(nrow);
    auto* urow = new QHBoxLayout;
    urow->addWidget(new QLabel("Unit"));
    unit_ = new QComboBox;
    for (const auto& [u, t] : kUnits) unit_->addItem(qs(t), qs(u));
    unit_->setItemData(unit_->findData("mpc"), "Comoving", Qt::ToolTipRole);
    unit_->setItemData(unit_->findData("mpc_h"), qs(ctx_.hubble ? fmt("Comoving, h = %.4g", *ctx_.hubble) : "h not known for this output"),
                       Qt::ToolTipRole);
    if (!ctx_.hubble)
        if (auto* m = qobject_cast<QStandardItemModel*>(unit_->model())) m->item(unit_->findData("mpc_h"))->setEnabled(false);
    urow->addWidget(unit_, 1);
    al->addLayout(urow);
    right->addWidget(ag);
    right->addWidget(ov);
    right->addStretch(1);
    if (ctx_.view3d) {                           // (a picture of the screen: what does not act on it is not there)
        for (QWidget* w : std::initializer_list<QWidget*>{first, pic, ag, panel_titles_, arrows_, fw, voids_, critical_}) w->hide();
        ov->setTitle("Colour bar");
        cols->setStretch(0, 0);
    }

    note_ = new QLabel("");
    note_->setWordWrap(true);
    note_->setStyleSheet("color: gray");
    v->addWidget(note_);
    // the buttons
    auto* brow = new QHBoxLayout;
    brow->addStretch(1);
    auto* cancel = new QPushButton("Cancel");
    connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
    brow->addWidget(cancel);
    auto* ok = new QPushButton("OK");
    connect(ok, &QPushButton::clicked, this, &QDialog::accept);
    brow->addWidget(ok);
    save_btn_ = new QPushButton("Save…");
    save_btn_->setDefault(true);
    save_btn_->setEnabled(can_save);
    connect(save_btn_, &QPushButton::clicked, this, [this] {
        save_now = true;
        accept();
    });
    brow->addWidget(save_btn_);
    v->addLayout(brow);

    fill(opened_);
    select_preset();
    connect(preset_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { preset_picked(); });
    for (QAbstractButton* w : {static_cast<QAbstractButton*>(kind_figure_), static_cast<QAbstractButton*>(kind_full_),
                               static_cast<QAbstractButton*>(match_), static_cast<QAbstractButton*>(transparent_),
                               static_cast<QAbstractButton*>(serif_), static_cast<QAbstractButton*>(colorbar_),
                               static_cast<QAbstractButton*>(colorbar_label_), static_cast<QAbstractButton*>(arrows_),
                               static_cast<QAbstractButton*>(voids_), static_cast<QAbstractButton*>(critical_),
                               static_cast<QAbstractButton*>(title_), static_cast<QAbstractButton*>(panel_titles_),
                               static_cast<QAbstractButton*>(frame_), static_cast<QAbstractButton*>(ticks_),
                               static_cast<QAbstractButton*>(tick_labels_), static_cast<QAbstractButton*>(axis_names_),
                               static_cast<QAbstractButton*>(units_), static_cast<QAbstractButton*>(title_overlays_)})
        connect(w, &QAbstractButton::toggled, this, [this](bool) { edited(); });
    for (QComboBox* w : {format_, width_unit_, margins_, unit_})
        connect(w, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { edited(); });
    connect(dpi_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { edited(); });
    connect(font_scale_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { edited(); });
    connect(flow_width_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { edited(); });
    connect(width_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double) { edited(); });
    connect(pad_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double) { edited(); });
    sync();
}

void OptionsDialog::fill(const json::object& o) {
    filling_ = true;
    (o.at("kind").as_string() == "full" ? kind_full_ : kind_figure_)->setChecked(true);
    format_->setCurrentIndex(std::max(0, format_->findData(qs(std::string(o.at("format").as_string())))));
    dpi_->setValue(int(o.at("dpi").as_int64()));
    match_->setChecked(o.at("match_data").as_bool());
    width_->setValue(o.at("width").as_double());
    width_unit_->setCurrentIndex(std::max(0, width_unit_->findData(qs(std::string(o.at("width_unit").as_string())))));
    margins_->setCurrentIndex(kind_full_->isChecked() ? 0 : std::max(0, margins_->findData(qs(std::string(o.at("margins").as_string())))));
    pad_->setValue(o.at("pad").as_double());
    font_scale_->setValue(int(std::lround(100 * o.at("font_scale").as_double())));
    flow_width_->setValue(int(std::lround(100 * o.at("flow_width").as_double())));
    transparent_->setChecked(o.at("transparent").as_bool());
    serif_->setChecked(o.at("serif").as_bool());
    const std::pair<const char*, QCheckBox*> boxes[] = {
        {"title", title_},     {"panel_titles", panel_titles_}, {"frame", frame_},   {"ticks", ticks_},
        {"tick_labels", tick_labels_}, {"axis_names", axis_names_}, {"units", units_}, {"colorbar", colorbar_},
        {"colorbar_label", colorbar_label_}, {"arrows", arrows_}, {"voids", voids_}, {"critical", critical_},
        {"title_overlays", title_overlays_}};
    for (const auto& [k, w] : boxes) w->setChecked(o.at(k).as_bool());
    std::string unit(o.at("unit").as_string());
    if (unit == "mpc_h" && !ctx_.hubble) unit = "mpc";
    unit_->setCurrentIndex(std::max(0, unit_->findData(qs(unit))));
    filling_ = false;
}

// the data decide how many pixels wide the picture is: a number typed for it would do nothing
bool OptionsDialog::data_width() const { return match_->isChecked() && width_unit_->currentData().toString() == "px"; }

json::object OptionsDialog::options() const {
    json::object d{{"kind", kind_full_->isChecked() ? "full" : "figure"},
                   {"format", ss(format_->currentData().toString())},
                   {"dpi", dpi_->value()},
                   {"match_data", match_->isChecked()},
                   {"width", data_width() ? 0.0 : width_->value()},
                   {"width_unit", ss(width_unit_->currentData().toString())},
                   {"margins", kind_full_->isChecked() ? "none" : ss(margins_->currentData().toString())},
                   {"pad", pad_->value()},
                   {"font_scale", font_scale_->value() / 100.0},
                   {"transparent", transparent_->isChecked()},
                   {"serif", serif_->isChecked()},
                   {"title", title_->isChecked()},
                   {"panel_titles", panel_titles_->isChecked()},
                   {"frame", frame_->isChecked()},
                   {"ticks", ticks_->isChecked()},
                   {"tick_labels", tick_labels_->isChecked()},
                   {"axis_names", axis_names_->isChecked()},
                   {"units", units_->isChecked()},
                   {"colorbar", colorbar_->isChecked()},
                   {"colorbar_label", colorbar_label_->isChecked()},
                   {"arrows", arrows_->isChecked()},
                   {"voids", voids_->isChecked()},
                   {"critical", critical_->isChecked()},
                   {"flow_width", flow_width_->value() / 100.0},
                   {"title_overlays", title_overlays_->isChecked()},
                   {"unit", ss(unit_->currentData().toString())}};
    json::object o = save::options(d);
    if (opened_.at("unit").as_string() == "mpc_h" && !ctx_.hubble && o.at("unit").as_string() == "mpc")
        o["unit"] = "mpc_h";                 // not offered for this output: the remembered choice stays
    const std::string t = ss(title_edit_->text().trimmed());
    if (!t.empty()) {
        o["title_text"] = t;
        o["title_for"] = ctx_.auto_title;
    }
    return o;
}

void OptionsDialog::select_preset() {
    const json::object cur = options();
    const std::string name = which_preset(cur);
    const bool b = preset_->blockSignals(true);
    const int custom = preset_->findData("custom");           // (an entry only while the options are no preset's)
    if (name.empty() && custom < 0) preset_->addItem("Custom", "custom");
    preset_->setCurrentIndex(preset_->findData(qs(name.empty() ? "custom" : name)));
    if (!name.empty() && custom >= 0) preset_->removeItem(custom);
    preset_->blockSignals(b);
}

void OptionsDialog::preset_picked() {
    const std::string name = ss(preset_->currentData().toString());
    if (name == "custom") return;
    fill(preset(name));
    sync();
    select_preset();
}

void OptionsDialog::edited() {
    if (filling_) return;
    sync();
    select_preset();
}

void OptionsDialog::sync() {
    const bool full = kind_full_->isChecked();
    const bool borderless = margins_->currentData().toString() == "none";
    const bool deco = ctx_.view3d || (!full && !borderless);
    const bool grid = ctx_.grid;
    for (QWidget* w : {static_cast<QWidget*>(dpi_), static_cast<QWidget*>(match_), static_cast<QWidget*>(width_),
                       static_cast<QWidget*>(width_unit_), static_cast<QWidget*>(margins_),
                       static_cast<QWidget*>(font_scale_), static_cast<QWidget*>(transparent_),
                       static_cast<QWidget*>(serif_)})
        w->setEnabled(!full);
    dpi_->setEnabled(!full && !match_->isChecked());
    width_->setEnabled(!full && !data_width());
    width_->setToolTip(!full && data_width() ? "Match the data sets it" : "");
    pad_->setEnabled(!full && margins_->currentData().toString() == "pad");
    for (QWidget* w : {static_cast<QWidget*>(title_), static_cast<QWidget*>(frame_), static_cast<QWidget*>(ticks_),
                       static_cast<QWidget*>(tick_labels_), static_cast<QWidget*>(axis_names_),
                       static_cast<QWidget*>(unit_), static_cast<QWidget*>(colorbar_)}) {
        w->setEnabled(deco);
        w->setToolTip(deco ? "" : full ? "Not at full resolution" : "Needs margins");
    }
    if (!ctx_.bar) colorbar_->setEnabled(false), colorbar_->setToolTip("This picture has none");
    title_edit_->setEnabled(deco && title_->isChecked());
    units_->setEnabled(deco && axis_names_->isChecked());
    colorbar_label_->setEnabled(deco && ctx_.bar && colorbar_->isChecked());
    panel_titles_->setEnabled(grid && !full);
    arrows_->setEnabled(!grid && ctx_.arrows);
    flow_width_->setEnabled(!grid && ctx_.arrows && arrows_->isChecked());
    title_overlays_->setEnabled(deco && !grid && title_->isChecked());
    voids_->setEnabled(ctx_.voids);
    critical_->setEnabled(!grid && ctx_.critical);
    const bool no_h = deco && unit_->currentData().toString() != "cells" && opened_.at("unit").as_string() == "mpc_h" && !ctx_.hubble;
    note_->setText(!no_h ? "" : !ctx_.box ? "Box not known: axes in cells" : "h not known: axes in Mpc");
    note_->setVisible(no_h);
}

std::string OptionsDialog::note_text() const { return ss(note_->text()); }

QWidget* OptionsDialog::widget(const std::string& name) const {
    const std::map<std::string, QWidget*> w{
        {"preset", preset_},         {"kind_figure", kind_figure_}, {"kind_full", kind_full_},
        {"format", format_},         {"dpi", dpi_},                 {"match", match_},
        {"width", width_},           {"width_unit", width_unit_},   {"margins", margins_},
        {"pad", pad_},               {"font_scale", font_scale_},   {"serif", serif_},
        {"transparent", transparent_}, {"colorbar", colorbar_},     {"colorbar_label", colorbar_label_},
        {"arrows", arrows_},         {"voids", voids_},             {"critical", critical_},
        {"flow_width", flow_width_}, {"title_overlays", title_overlays_},
        {"title", title_},           {"title_edit", title_edit_},   {"panel_titles", panel_titles_},
        {"frame", frame_},           {"ticks", ticks_},             {"tick_labels", tick_labels_},
        {"axis_names", axis_names_}, {"units", units_},             {"unit", unit_},
        {"save", save_btn_}};
    auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

// ------------------------------------------------------------------------------------------------- the drawer
Drawer::Drawer(QObject* parent) : QObject(parent) {}

Drawer::~Drawer() {
    if (native_.joinable()) native_.join();         // (its answer, posted to this object, is dropped with it)
    if (writer_.joinable()) writer_.join();         // (the files being saved are finished)
    if (proc_) {
        proc_->disconnect();
        proc_->kill();
        proc_->waitForFinished(2000);
    }
}

void Drawer::finish(bool ok, const std::string& text, const std::string& note) {
    auto done = std::move(done_);
    done_ = nullptr;
    std::error_code ec;
    std::filesystem::remove_all(folder_, ec);
    if (done) done(ok, text, note);
}

void Drawer::write(std::function<std::string()> file, std::function<void(bool, const std::string&)> done) {
    writer_ = std::thread([this, before = std::move(writer_), file = std::move(file), done = std::move(done)]() mutable {
        if (before.joinable()) before.join();
        bool ok = true;
        std::string text;
        try {
            text = file();
        } catch (const std::exception& e) {
            ok = false;
            text = e.what();
        }
        file = nullptr;
        QMetaObject::invokeMethod(this, [this, ok, text, done] {
            writing_--;
            if (done) done(ok, text);
        }, Qt::QueuedConnection);
    });
    writing_++;
}

void Drawer::start(const std::string& out, std::function<void(bool, const std::string&, const std::string&)> done, Bundle bundle) {
    if (drawing()) {
        done(false, "a figure is still being drawn: wait for it", "");
        return;
    }
    const std::string folder = folder_ = bundle_folder();
    done_ = std::move(done);
    const bool native = native_figures_on();
    if (native) prepare_native_fonts();              // (Qt's font list is filled on the GUI thread)
    native_busy_ = true;
    QPointer<Drawer> self(this);
    native_ = std::thread([self, before = std::move(native_), native, folder, out, bundle = std::move(bundle), this]() mutable {
        if (before.joinable()) before.join();        // (the last drawing's: finished but for its end)
        NativeResult r;
        r.status = NativeResult::Status::unsupported;
        std::string no_data, unwritten;              // (why there is nothing to draw; ... nothing to hand to the script)
        bool to_script = !native;
        try {
            const json::object figure = bundle(folder);
            bundle = nullptr;
            if (native) {
                r = draw_native(folder, out, &figure);
                to_script = r.status == NativeResult::Status::unsupported || r.status == NativeResult::Status::failed;
            }
            if (to_script) {
                std::ofstream o(folder + "/figure.json", std::ios::binary);
                o << py_json_dumps(figure);
                if (!o) unwritten = "cannot write " + folder + "/figure.json";
            }
        } catch (const std::exception& e) {
            no_data = *e.what() ? e.what() : "its data could not be written";
        }
        QMetaObject::invokeMethod(
            this,
            [self, r = std::move(r), out, to_script, no_data, unwritten] {
                if (!self) return;
                Drawer& d = *self;
                d.native_busy_ = false;
                if (!no_data.empty()) {
                    d.finish(false, no_data, "no_data");
                    return;
                }
                if (to_script && !unwritten.empty()) {
                    d.finish(false, unwritten, "");
                    return;
                }
                switch (r.status) {
                    case NativeResult::Status::written: d.finish(true, r.text, r.note); break;
                    case NativeResult::Status::too_large: d.finish(false, r.text, "too_large"); break;
                    case NativeResult::Status::unsupported: d.start_python(out, ""); break;
                    case NativeResult::Status::failed: d.start_python(out, r.text); break;
                }
            },
            Qt::QueuedConnection);
    });
}

void Drawer::start_python(const std::string& out, const std::string& why_not_native) {
    proc_ = new QProcess(this);
    proc_->setProcessChannelMode(QProcess::SeparateChannels);
    const std::string script = jobs::places().repo + "/python/plot/plot_explore_figure.py";
    const std::string native_note = why_not_native.empty() ? "" : "drawn with matplotlib: " + why_not_native;
    QObject::connect(proc_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
                     [this, native_note](int code, QProcess::ExitStatus st) {
                         const std::string out = ss(QString::fromUtf8(proc_->readAllStandardOutput()));
                         const std::string err = ss(QString::fromUtf8(proc_->readAllStandardError()));
                         proc_->deleteLater();
                         proc_ = nullptr;
                         // the last line is the script's answer: {"written": [...], "note": ...} or {"error": ...}
                         std::string line;
                         for (size_t a = 0; a < out.size();) {
                             size_t b = out.find('\n', a);
                             if (b == std::string::npos) b = out.size();
                             if (b > a) line = out.substr(a, b - a);
                             a = b + 1;
                         }
                         boost::system::error_code ec;
                         const json::value v = parse_json(line, ec);
                         if (!ec && v.is_object()) {
                             const auto& o = v.as_object();
                             if (const json::value* e = o.if_contains("error"); e && e->is_string()) {
                                 finish(false, std::string(e->as_string()), "too_large");
                                 return;
                             }
                             std::string written, note;
                             if (const json::value* w = o.if_contains("written"); w && w->is_array())
                                 for (const auto& x : w->as_array())
                                     if (x.is_string()) written += (written.empty() ? "" : ", ") + std::string(x.as_string());
                             if (const json::value* n = o.if_contains("note"); n && n->is_string()) note = std::string(n->as_string());
                             if (!native_note.empty()) note += (note.empty() ? "" : "; ") + native_note;
                             if (code == 0 && st == QProcess::NormalExit && !written.empty()) {
                                 finish(true, written, note);
                                 return;
                             }
                         }
                         std::string why = err;
                         const auto k = why.find_last_not_of("\n ");
                         why = k == std::string::npos ? "" : why.substr(0, k + 1);
                         if (const auto nl = why.rfind('\n'); nl != std::string::npos) why = why.substr(nl + 1);
                         finish(false, why.empty() ? "the figure could not be drawn" : why, "");
                     });
    QObject::connect(proc_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
        if (e != QProcess::FailedToStart || !proc_) return;
        proc_->deleteLater();
        proc_ = nullptr;
        finish(false, "Python not found (" + jobs::analysis_python() + "): open Settings", "");
    });
    proc_->start(qs(jobs::analysis_python()), {qs(script), qs(folder_), qs(out)});
}

std::string bundle_folder() {
    std::string t = (std::filesystem::temp_directory_path() / "lamina-figure-XXXXXX").generic_string();
    std::vector<char> b(t.begin(), t.end());
    b.push_back('\0');
    if (!mkdtemp(b.data())) throw std::runtime_error("no temporary folder: is the disk full?");
    return std::string(b.data());
}

}  // namespace lamina::app::save
