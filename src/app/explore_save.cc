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

#include "../analysis/explore_data.h"
#include "../analysis/explore_voids.h"
#include "../analysis/jobs.h"
#include "../analysis/util.h"
#include "figure_draw.h"

namespace lamina::app::save {

namespace ex = lamina::explore;

namespace {
QString qs(const std::string& s) { return QString::fromStdString(s); }
std::string ss(const QString& s) { return s.toStdString(); }
template <class... A>
std::string fmt(const char* f, A... a) {
    char b[512];
    std::snprintf(b, sizeof b, f, a...);
    return b;
}
std::string lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
std::string suffix_of(const std::string& path) {               // '.png' -> 'png' (lower case), '' without
    const std::string name = std::filesystem::path(path).filename().generic_string();
    const auto k = name.rfind('.');
    return k == std::string::npos || k == 0 ? "" : lower(name.substr(k + 1));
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
    {"tight", "Tight crop"}, {"pad", "Tight crop with this padding"}, {"none", "None: the map fills the file"}};
const std::vector<std::array<std::string, 2>> kPresetNames{
    {"standard", "Standard"},
    {"publication", "Publication: vector PDF, 300 dpi"},
    {"bare", "Bare image: the map alone, full resolution"},
    {"slide", "Slide: large fonts"}};

const std::map<std::string, std::string>& preset_tips() {
    static const std::map<std::string, std::string> t{
        {"standard", "What Save image and Save figure always wrote: title, axes in Mpc, colour bar, arrows, void "
                     "outlines and critical points as on screen, PNG at 200 dpi, cropped tight"},
        {"publication", "Everything on, as a vector PDF (the text stays text, editable) with serif text; a PNG or "
                        "TIFF chosen in the file dialog gets 300 dpi"},
        {"bare", "Only the map and the contour lines it shows: no frame, axes, title, colour bar, arrows or outlines; "
                 "one data pixel per image pixel, the colours and range as on screen"},
        {"slide", "Everything on with fonts 1.8 times larger, for a projector"},
        {"last", "The options you used last (remembered between sessions)"},
        {"custom", "Your changes to a preset"}};
    return t;
}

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
    const std::string name = p.empty() ? "your options" : kPresetShort.at(p);
    std::string f(o.at("format").as_string());
    for (char& c : f) c = char(std::toupper(static_cast<unsigned char>(c)));
    if (writes_pixels(o)) return name + ": " + f + " at the data's own resolution";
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
    const bool ps = !fam.empty() && o.estimator_label() == "PS-DTFE";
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
            const double pos = o.lo()[size_t(axis)] + (double(m.index) + 0.5) * o.length()[size_t(axis)] / double(o.n);
            place.push_back(std::string(1, kAxes[axis]) + num(pos) + "Mpc");
        } else {
            place.push_back(std::string(1, kAxes[axis]) + "-cell" + std::to_string(m.index));
        }
        if (m.thickness > 1 && !m.other) place.push_back("slab" + std::to_string(m.thickness));
    }
    std::string field = field_piece(o, m.field, m.component, m.gradient);
    if (m.hires) {                                // explore_save.map_stem: the hi-res plane's place and points
        const auto& h = *m.hires;
        place = {std::string(1, kAxes[h.rest[0]]) + kAxes[h.rest[1]] + "-plane",
                 std::string(1, kAxes[h.axis]) + num(h.center) + "Mpc", h.piece};
        const bool fam = !o.gradient_family(m.field, m.gradient).empty() && o.estimator_label() == "PS-DTFE";
        field = name_piece(o, m.field, m.component) + (fam ? "-" + family_piece("stream") : "");   // point values
    }
    if (m.zoom) {
        const auto& z = *m.zoom;
        place.push_back("zoom-" + std::string(1, kAxes[z.rest[0]]) + num(z.lo[0]) + "to" + num(z.hi[0]) + "-" +
                        std::string(1, kAxes[z.rest[1]]) + num(z.lo[1]) + "to" + num(z.hi[1]) +
                        (o.box ? "Mpc" : "cells"));
        place.push_back(std::to_string(z.n0) + "pts" + (z.exact ? "-exact" : ""));
        const bool ps = !z.family.empty() && o.estimator_label() == "PS-DTFE";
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
        any_ps = any_ps || p->out->estimator_label() == "PS-DTFE";
        all3 = all3 && p->out->dim == 3;
        boxed = boxed && bool(p->out->box);
    }
    std::string field = shared(names);
    const std::string fam = shared(fams);
    if (!field.empty() && !fam.empty() && any_ps) field += "-" + family_piece(fam);
    std::vector<std::string> place;
    if (all3) {
        std::array<int, 2> rest{};
        for (int a = 0, k = 0; a < 3; a++)
            if (a != g.axis) rest[size_t(k++)] = a;
        place.push_back(std::string(1, kAxes[rest[0]]) + kAxes[rest[1]] + "-plane");
        place.push_back(boxed ? std::string(1, kAxes[g.axis]) + num(g.position) + "Mpc"
                              : std::string(1, kAxes[g.axis]) + std::to_string(int(std::lround(100 * g.rel))) + "pct");
    }
    const ex::OutputSet& first = *ps[0]->out;
    const double cell = first.box ? first.length()[0] / double(first.n) : 1.0;
    std::vector<std::string> all{shared(named[0]), field, shared(named[1]), shared(named[2]), shared(named[3]),
                                 "figure-grid-" + std::to_string(g.rows) + "x" + std::to_string(g.cols)};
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
                                   {"level", k < levels.size() ? json::value(levels[k]) : json::value(nullptr)},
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

json::object arrows_json(const ArrowLayer& a, const Frame& f) {
    constexpr double kArrowLength = 0.9;                       // explore_canvas: a unit vector is 0.9 of a block
    json::array x, y, u, v;
    for (size_t k = 0; k < a.x.size(); k++) {
        const double ex = a.dx[k] * kArrowLength * a.spacing, ey = a.dy[k] * kArrowLength * a.spacing;
        x.push_back(f.x(a.x[k]));
        y.push_back(f.y(a.y[k]));
        u.push_back(ex * f.sx());
        v.push_back(-ey * f.sy());
    }
    json::object o{{"x", x}, {"y", y}, {"u", u}, {"v", v}, {"key", nullptr}};
    if (a.key_speed > 0 && a.key_length > 0)
        o["key"] = json::object{{"length", a.key_length * kArrowLength * a.spacing * f.sx()},
                                {"text", ss(QString::number(a.key_speed, 'g', 3) + " " + a.unit)}};
    return o;
}

json::object voids_json(const VoidLayer& v, const Frame& f) {
    auto ring = [&](const VoidLayer::Ring& r) {
        const auto e = ex::scale_ellipse(r.rx, r.ry, -r.angle, f.sx(), f.sy());
        return json::array{f.x(r.x), f.y(r.y), e[0], e[1], e[2], r.dashed};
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
    if (!fl.key_label.isEmpty()) {
        json::array lut;
        for (uint8_t b : fl.key_lut) lut.push_back(int(b));
        o["key"] = json::object{{"label", ss(fl.key_label)}, {"lo", ss(fl.key_lo)}, {"hi", ss(fl.key_hi)}, {"lut", lut}};
    }
    return o;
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
    auto* top = new QHBoxLayout;
    top->addWidget(new QLabel("Preset:"));
    preset_ = new QComboBox;
    std::vector<std::array<std::string, 2>> names = kPresetNames;
    names.push_back({"last", "Your last choice"});
    names.push_back({"custom", "Custom (your changes)"});
    for (const auto& [key, text] : names) {
        preset_->addItem(qs(text), qs(key));
        preset_->setItemData(preset_->count() - 1, qs(preset_tips().at(key)), Qt::ToolTipRole);
    }
    preset_->setToolTip("Fill in every option at once; your choices are remembered between sessions");
    top->addWidget(preset_, 1);
    v->addLayout(top);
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
    kind_full_->setToolTip("One data pixel is one image pixel: no interpolation, the colours, range and contour lines\n"
                           "as on screen, the arrows, void outlines and critical points when ticked below.");
    kind_figure_->setToolTip("The figure as matplotlib draws it, at the resolution below");
    auto* grp = new QButtonGroup(this);
    grp->addButton(kind_figure_);
    grp->addButton(kind_full_);
    pv->addWidget(kind_figure_);
    pv->addWidget(kind_full_);
    auto* form = new QFormLayout;
    pv->addLayout(form);
    format_ = new QComboBox;
    for (const auto& [f, t] : kFormats) format_->addItem(qs(t), qs(f));
    format_->setToolTip("The file dialog offers this format first; the name you type there decides (.png, .pdf, .svg, "
                        ".tif). PDF and SVG keep the text as text.");
    form->addRow("Format", format_);
    auto* drow = new QHBoxLayout;
    dpi_ = new QSpinBox;
    dpi_->setRange(kDpiMin, kDpiMax);
    dpi_->setSuffix(" dpi");
    dpi_->setToolTip(qs(fmt("Dots per inch of a PNG or TIFF, and of the map inside a PDF or SVG (%d to %d)", kDpiMin,
                            kDpiMax)));
    drow->addWidget(dpi_);
    match_ = new QCheckBox("match the data");
    match_->setToolTip(qs(fmt("The dpi at which the map's axes hold one image pixel per data pixel (at most %d dpi):\n"
                              "the full resolution with the axes and colour bar around it.",
                              kDpiMax)));
    drow->addWidget(match_);
    drow->addStretch(1);
    form->addRow("Resolution", drow);
    auto* wrow = new QHBoxLayout;
    width_ = new QDoubleSpinBox;
    width_->setRange(0.0, 100000.0);
    width_->setDecimals(2);
    width_->setSpecialValueText("as laid out");
    width_->setToolTip("The saved file's width (the tight crop included); 'as laid out' keeps the layout's own size "
                       "(7 inches for one map)");
    wrow->addWidget(width_, 1);
    width_unit_ = new QComboBox;
    width_unit_->addItem("inches", "in");
    width_unit_->addItem("pixels", "px");
    wrow->addWidget(width_unit_);
    form->addRow("Width", wrow);
    auto* mrow = new QHBoxLayout;
    margins_ = new QComboBox;
    for (const auto& [m, t] : kMargins) margins_->addItem(qs(t), qs(m));
    margins_->setToolTip("Tight crop: the white space around the figure cut away; None: the map fills the whole file, "
                         "without title, axes or colour bar");
    mrow->addWidget(margins_, 1);
    pad_ = new QDoubleSpinBox;
    pad_->setRange(0.0, 2.0);
    pad_->setSingleStep(0.05);
    pad_->setSuffix(" in");
    pad_->setToolTip("The white space kept around the crop, in inches");
    mrow->addWidget(pad_);
    form->addRow("Margins", mrow);
    font_scale_ = new QSpinBox;
    font_scale_->setRange(50, 300);
    font_scale_->setSingleStep(10);
    font_scale_->setSuffix(" %");
    font_scale_->setToolTip("Every text of the figure scaled by this");
    form->addRow("Font size", font_scale_);
    serif_ = new QCheckBox("Serif text");
    serif_->setToolTip("Serif text with Computer Modern maths, as in many papers");
    pv->addWidget(serif_);
    transparent_ = new QCheckBox("Transparent background");
    transparent_->setToolTip("No white behind the axes and text (PNG, TIFF, PDF, SVG)");
    pv->addWidget(transparent_);
    left->addWidget(pic);

    // Colour bar and overlays
    auto* ov = new QGroupBox("Colour bar and overlays");
    auto* ol = new QVBoxLayout(ov);
    colorbar_ = new QCheckBox("Colour bar");
    colorbar_label_ = new QCheckBox("its label");
    auto* crow = new QHBoxLayout;
    crow->addWidget(colorbar_);
    crow->addWidget(colorbar_label_);
    crow->addStretch(1);
    ol->addLayout(crow);
    arrows_ = new QCheckBox("Arrows and flow lines (when the map shows them)");
    voids_ = new QCheckBox("Void outlines (when the map shows them)");
    voids_->setToolTip("With the outlines drawn, a CSV of those voids is written beside a saved map");
    critical_ = new QCheckBox("Critical points (when the map shows them)");
    critical_->setToolTip("The minima, saddles and maxima marked on the map, as on screen");
    ol->addWidget(arrows_);
    auto* fwrow = new QHBoxLayout;
    fwrow->addSpacing(20);
    fwrow->addWidget(new QLabel("Flow line width"));
    flow_width_ = new QSpinBox;
    flow_width_->setRange(10, 200);
    flow_width_->setSingleStep(10);
    flow_width_->setSuffix(" %");
    flow_width_->setToolTip("The flow lines, their arrowheads and release dots in a saved figure, as a share of how "
                            "thick they are on screen: 50 % (the default) keeps the field underneath visible");
    fwrow->addWidget(flow_width_);
    fwrow->addStretch(1);
    ol->addLayout(fwrow);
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
    title_edit_->setToolTip("Empty: the map's own title (shown greyed). A title typed here is used for this map only; a "
                            "new field, slice or output gets its own title again.");
    {
        const json::value* t = opened_.if_contains("title_text");
        const json::value* tf = opened_.if_contains("title_for");
        const std::string tt = t && t->is_string() ? std::string(t->as_string()) : "";
        const std::string tfor = tf && tf->is_string() ? std::string(tf->as_string()) : ctx_.auto_title;
        if (!tt.empty() && tfor == ctx_.auto_title) title_edit_->setText(qs(tt));
    }
    tl->addWidget(title_edit_);
    title_overlays_ = new QCheckBox("Name the overlays in the title (contours, flow lines, outlines…)");
    title_overlays_->setToolTip("Adds what is drawn over the field to the title, e.g. '· streamlines' or '· path "
                                "lines z = 1.00–0.00 · void outlines'; a typed title gets them too");
    tl->addWidget(title_overlays_);
    panel_titles_ = new QCheckBox("Panel titles (the figure grid)");
    panel_titles_->setToolTip("Each panel's title, or its small label inside when the axes are merged");
    tl->addWidget(panel_titles_);
    right->addWidget(tg);

    // Axes
    auto* ag = new QGroupBox("Axes");
    auto* al = new QVBoxLayout(ag);
    auto* arow = new QHBoxLayout;
    frame_ = new QCheckBox("Frame");
    frame_->setToolTip("The border around the map (the axes' spines)");
    ticks_ = new QCheckBox("Ticks");
    tick_labels_ = new QCheckBox("Tick labels");
    for (QWidget* w : {static_cast<QWidget*>(frame_), static_cast<QWidget*>(ticks_), static_cast<QWidget*>(tick_labels_)})
        arow->addWidget(w);
    arow->addStretch(1);
    al->addLayout(arow);
    auto* nrow = new QHBoxLayout;
    axis_names_ = new QCheckBox("Axis names");
    units_ = new QCheckBox("with the unit");
    units_->setToolTip("'x [Mpc]' rather than 'x'");
    nrow->addWidget(axis_names_);
    nrow->addWidget(units_);
    nrow->addStretch(1);
    al->addLayout(nrow);
    auto* urow = new QHBoxLayout;
    urow->addWidget(new QLabel("Unit"));
    unit_ = new QComboBox;
    for (const auto& [u, t] : kUnits) unit_->addItem(qs(t), qs(u));
    const std::map<std::string, std::string> tips{
        {"mpc", std::string("Comoving Mpc, h-free, as the code stores them") + (ctx_.box ? "" : " (no box known: cells)")},
        {"mpc_h", ctx_.hubble ? fmt("Comoving Mpc/h, h = %.4g from the snapshot's header", *ctx_.hubble)
                              : "Not known for this output: its snapshot header gives no h for an h-free box"},
        {"cells", "The grid's cells, counted from the box's low corner"}};
    for (int i = 0; i < unit_->count(); i++) unit_->setItemData(i, qs(tips.at(ss(unit_->itemData(i).toString()))), Qt::ToolTipRole);
    if (!ctx_.hubble)
        if (auto* m = qobject_cast<QStandardItemModel*>(unit_->model())) m->item(unit_->findData("mpc_h"))->setEnabled(false);
    unit_->setToolTip("The unit of the tick values and of the axis names");
    urow->addWidget(unit_, 1);
    al->addLayout(urow);
    right->addWidget(ag);
    right->addWidget(ov);
    right->addStretch(1);

    note_ = new QLabel("");
    note_->setWordWrap(true);
    note_->setStyleSheet("color: gray");
    v->addWidget(note_);
    // the buttons
    auto* brow = new QHBoxLayout;
    auto* defaults_btn = new QPushButton("Reset to Standard");
    defaults_btn->setToolTip("Back to what was always saved (the Standard preset)");
    connect(defaults_btn, &QPushButton::clicked, this, [this] { preset_->setCurrentIndex(preset_->findData("standard")); });
    brow->addWidget(defaults_btn);
    brow->addStretch(1);
    auto* cancel = new QPushButton("Cancel");
    connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
    brow->addWidget(cancel);
    auto* ok = new QPushButton("OK");
    ok->setToolTip("Use these options for every save from now on");
    connect(ok, &QPushButton::clicked, this, &QDialog::accept);
    brow->addWidget(ok);
    save_btn_ = new QPushButton("Save…");
    save_btn_->setToolTip("Use these options and save the map (or the figure grid) now");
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
    margins_->setCurrentIndex(std::max(0, margins_->findData(qs(std::string(o.at("margins").as_string())))));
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

json::object OptionsDialog::options() const {
    json::object d{{"kind", kind_full_->isChecked() ? "full" : "figure"},
                   {"format", ss(format_->currentData().toString())},
                   {"dpi", dpi_->value()},
                   {"match_data", match_->isChecked()},
                   {"width", width_->value()},
                   {"width_unit", ss(width_unit_->currentData().toString())},
                   {"margins", ss(margins_->currentData().toString())},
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
    std::string name = which_preset(cur);
    if (name.empty()) name = persistent(cur) == persistent(opened_) ? "last" : "custom";
    const bool b = preset_->blockSignals(true);
    preset_->setCurrentIndex(preset_->findData(qs(name)));
    preset_->blockSignals(b);
}

void OptionsDialog::preset_picked() {
    const std::string name = ss(preset_->currentData().toString());
    if (name == "custom") return;
    const json::object keep{{"title_text", ss(title_edit_->text())}};
    fill(name == "last" ? opened_ : preset(name, &keep));
    sync();
}

void OptionsDialog::edited() {
    if (filling_) return;
    sync();
    select_preset();
}

void OptionsDialog::sync() {
    const bool full = kind_full_->isChecked();
    const bool borderless = margins_->currentData().toString() == "none";
    const bool deco = !full && !borderless;
    const bool grid = ctx_.grid;
    for (QWidget* w : {static_cast<QWidget*>(dpi_), static_cast<QWidget*>(match_), static_cast<QWidget*>(width_),
                       static_cast<QWidget*>(width_unit_), static_cast<QWidget*>(margins_),
                       static_cast<QWidget*>(font_scale_), static_cast<QWidget*>(transparent_),
                       static_cast<QWidget*>(serif_)})
        w->setEnabled(!full);
    dpi_->setEnabled(!full && !match_->isChecked());
    pad_->setEnabled(!full && margins_->currentData().toString() == "pad");
    for (QWidget* w : {static_cast<QWidget*>(title_), static_cast<QWidget*>(frame_), static_cast<QWidget*>(ticks_),
                       static_cast<QWidget*>(tick_labels_), static_cast<QWidget*>(axis_names_),
                       static_cast<QWidget*>(unit_), static_cast<QWidget*>(colorbar_)})
        w->setEnabled(deco);
    title_edit_->setEnabled(deco && title_->isChecked());
    units_->setEnabled(deco && axis_names_->isChecked());
    colorbar_label_->setEnabled(deco && colorbar_->isChecked());
    panel_titles_->setEnabled(grid && !full);
    arrows_->setEnabled(!grid && ctx_.arrows);
    flow_width_->setEnabled(!grid && ctx_.arrows && arrows_->isChecked());
    title_overlays_->setEnabled(deco && !grid && title_->isChecked());
    voids_->setEnabled(ctx_.voids);
    critical_->setEnabled(!grid && ctx_.critical);
    std::vector<std::string> notes;
    if (full) {
        notes.push_back(std::string("Full resolution: ") + (grid ? "the panels" : "the map") + " alone" +
                        (ctx_.pixels ? fmt(", %lld × %lld pixels", (long long)ctx_.pixels->first,
                                           (long long)ctx_.pixels->second)
                                     : "") +
                        "; the title, axes and colour bar are not drawn.");
    } else if (borderless && match_->isChecked() && !(width_->value() > 0)) {
        notes.push_back("No margins with 'match the data': the file is the map's own pixels, unresampled (as Full "
                        "resolution).");
    } else if (borderless) {
        notes.push_back("No margins: the map fills the file, without title, axes or colour bar. Tick 'match the data' "
                        "(no width) for the map's own pixels, unresampled.");
    }
    if (deco && unit_->currentData().toString() != "cells" && opened_.at("unit").as_string() == "mpc_h" && !ctx_.hubble)
        notes.push_back(std::string(!ctx_.box ? "No box is known for this output: its axes are in cells."
                                              : "This output's h is not known: its axes are in Mpc.") +
                        " Mpc/h stays your choice for the outputs that know their h.");
    if (grid) notes.push_back("The figure grid draws no arrows, flow lines or critical points.");
    else if (!ctx_.arrows) notes.push_back("The map shows no arrows or flow lines now.");
    if (!ctx_.voids) notes.push_back("No void outlines on screen now.");
    std::string s;
    for (const auto& n : notes) s += (s.empty() ? "" : " ") + n;
    note_->setText(qs(s));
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
    if (proc_) {
        proc_->disconnect();
        proc_->kill();
        proc_->waitForFinished(2000);
    }
}

bool Drawer::busy() const { return proc_ != nullptr || native_busy_; }

void Drawer::finish(bool ok, const std::string& text, const std::string& note) {
    auto done = std::move(done_);
    done_ = nullptr;
    if (std::getenv("LAMINA_KEEP_FIGURE_DATA") == nullptr) {
        std::error_code ec;
        std::filesystem::remove_all(folder_, ec);
    }
    if (done) done(ok, text, note);
}

void Drawer::start(const std::string& folder, const std::string& out,
                   std::function<void(bool, const std::string&, const std::string&)> done,
                   std::shared_ptr<const json::object> figure) {
    if (busy()) {
        done(false, "a figure is being drawn: wait for it", "");
        return;
    }
    folder_ = folder;
    done_ = std::move(done);
    // the description for the script (written on the worker thread when the native drawer hands the figure over)
    auto write_figure = [folder](const json::object& f) {
        std::ofstream o(folder + "/figure.json", std::ios::binary);
        o << py_json_dumps(f);
        if (!o) throw std::runtime_error("cannot write " + folder + "/figure.json");
    };
    if (!native_figures_on()) {
        try {
            if (figure) write_figure(*figure);
        } catch (const std::exception& e) {
            finish(false, e.what(), "");
            return;
        }
        start_python(out, "");
        return;
    }
    prepare_native_fonts();                          // (Qt's font list is filled on the GUI thread)
    if (native_.joinable()) native_.join();          // the last drawing's finished worker
    native_busy_ = true;
    QPointer<Drawer> self(this);
    native_ = std::thread([self, folder, out, figure, write_figure, this] {
        NativeResult r = draw_native(folder, out, figure.get());
        const bool to_script = r.status == NativeResult::Status::unsupported || r.status == NativeResult::Status::failed;
        std::string unwritten;                       // (the description could not be written for the script)
        if (figure && (to_script || std::getenv("LAMINA_KEEP_FIGURE_DATA"))) {
            try {
                write_figure(*figure);
            } catch (const std::exception& e) {
                unwritten = e.what();
            }
        }
        QMetaObject::invokeMethod(
            this,
            [self, r = std::move(r), out, to_script, unwritten] {
                if (!self) return;
                Drawer& d = *self;
                d.native_busy_ = false;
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
    const std::string native_note = why_not_native.empty() ? "" : "the app's own drawing failed (" + why_not_native + ")";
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
                         finish(false, why.empty() ? "the figure script failed (exit " + std::to_string(code) + ")" : why, "");
                     });
    QObject::connect(proc_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
        if (e != QProcess::FailedToStart || !proc_) return;
        proc_->deleteLater();
        proc_ = nullptr;
        finish(false, "could not start " + jobs::analysis_python() + " for the figure", "");
    });
    proc_->start(qs(jobs::analysis_python()), {qs(script), qs(folder_), qs(out)});
}

std::string bundle_folder() {
    std::string t = (std::filesystem::temp_directory_path() / "lamina-figure-XXXXXX").generic_string();
    std::vector<char> b(t.begin(), t.end());
    b.push_back('\0');
    if (!mkdtemp(b.data())) throw std::runtime_error("cannot make a temporary folder for the figure");
    return std::string(b.data());
}

}  // namespace lamina::app::save
