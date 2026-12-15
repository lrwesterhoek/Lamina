// The launcher's words (launcher_text.h): presets.py and runspec.py's text tables, and textwrap by hand.
#include "launcher_text.h"

#include <algorithm>
#include <mutex>
#include <set>
#include <sys/stat.h>

#include "jobs_detail.h"
#include "proc.h"

namespace lamina::texts {

namespace {

// ---------------------------------------------------------------- UTF-8 <-> code points
std::u32string decode(const std::string& s) {
    std::u32string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        char32_t cp;
        size_t n;
        if (c < 0x80) cp = c, n = 1;
        else if ((c >> 5) == 6) cp = c & 0x1f, n = 2;
        else if ((c >> 4) == 14) cp = c & 0x0f, n = 3;
        else if ((c >> 3) == 30) cp = c & 0x07, n = 4;
        else cp = 0xfffd, n = 1;
        if (i + n > s.size()) n = 1, cp = 0xfffd;
        for (size_t k = 1; k < n; k++) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3f);
        out.push_back(cp);
        i += n;
    }
    return out;
}

std::string encode(const std::u32string& s) {
    std::string out;
    out.reserve(s.size());
    for (char32_t c : s) {
        if (c < 0x80) out.push_back(char(c));
        else if (c < 0x800) out.push_back(char(0xc0 | (c >> 6))), out.push_back(char(0x80 | (c & 0x3f)));
        else if (c < 0x10000)
            out.push_back(char(0xe0 | (c >> 12))), out.push_back(char(0x80 | ((c >> 6) & 0x3f))),
                out.push_back(char(0x80 | (c & 0x3f)));
        else
            out.push_back(char(0xf0 | (c >> 18))), out.push_back(char(0x80 | ((c >> 12) & 0x3f))),
                out.push_back(char(0x80 | ((c >> 6) & 0x3f))), out.push_back(char(0x80 | (c & 0x3f)));
    }
    return out;
}

// Python's str classes, for the characters the launcher's texts hold: ASCII exactly; Latin-1, Latin Extended and
// Greek letters, the super- and subscript digits and µ as word characters; every other character (punctuation,
// dashes, arrows, maths, combining marks) not
bool is_digit(char32_t c) { return c >= '0' && c <= '9'; }     // \d (Nd)
bool is_word(char32_t c) {                                     // \w
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || is_digit(c) || c == '_';
    if (c == 0xaa || c == 0xb2 || c == 0xb3 || c == 0xb5 || c == 0xb9 || c == 0xba || (c >= 0xbc && c <= 0xbe))
        return true;
    if (c >= 0xc0 && c <= 0x24f) return c != 0xd7 && c != 0xf7;
    if (c >= 0x370 && c <= 0x3ff) return c != 0x37e && c != 0x387 && c != 0x375;
    if (c >= 0x400 && c <= 0x481) return true;
    if (c == 0x2070 || c == 0x2071 || (c >= 0x2074 && c <= 0x2079) || c == 0x207f || (c >= 0x2080 && c <= 0x2089))
        return true;
    return false;
}
bool is_letter(char32_t c) { return is_word(c) && !is_digit(c); }        // [^\d\W]
bool is_wp(char32_t c) {                                                   // [\w!"'&.,?]
    return is_word(c) || c == '!' || c == '"' || c == '\'' || c == '&' || c == '.' || c == ',' || c == '?';
}
bool is_tw_space(char32_t c) {                                             // textwrap's _whitespace
    return c == '\t' || c == '\n' || c == 0x0b || c == 0x0c || c == '\r' || c == ' ';
}
bool is_space(char32_t c) {                                                // str.isspace / \s
    return is_tw_space(c) || c == 0x1c || c == 0x1d || c == 0x1e || c == 0x1f || c == 0x85 || c == 0xa0 ||
           c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f ||
           c == 0x205f || c == 0x3000;
}
bool blank(const std::u32string& s) {                                      // s.strip() == ''
    return std::all_of(s.begin(), s.end(), is_space);
}

// textwrap's wordsep_re, matched at i (every position starts a match): the chunk's end
size_t wordsep_end(const std::u32string& t, size_t i) {
    const size_t n = t.size();
    auto at = [&](size_t k) -> char32_t { return k < n ? t[k] : 0; };
    if (is_tw_space(t[i])) {
        size_t j = i;
        while (j < n && is_tw_space(t[j])) j++;
        return j;
    }
    auto dashes_then_word = [&](size_t k) {       // (?=-{2,}\w) at k
        size_t m = k;
        while (m < n && t[m] == '-') m++;
        return m - k >= 2 && m < n && is_word(t[m]);
    };
    if (i > 0 && is_wp(t[i - 1]) && t[i] == '-' && dashes_then_word(i)) {    // em-dash between words
        size_t m = i;
        while (m < n && t[m] == '-') m++;
        return m;
    }
    for (size_t j = i + 1; j <= n; j++) {         // \S+? then one of the endings
        if (is_tw_space(t[j - 1])) break;         // (cannot happen: the end-of-word ending stops at a space first)
        // a hyphenated word: '-' after two letters or letter-letter, before letter (-) letter
        if (j < n && t[j] == '-') {
            const size_t e = j + 1;
            const bool behind = (e >= 3 && is_letter(t[e - 3]) && is_letter(t[e - 2])) ||
                                (e >= 4 && is_letter(t[e - 4]) && t[e - 3] == '-' && is_letter(t[e - 2]));
            const bool ahead = is_letter(at(e)) && (is_letter(at(e + 1)) || (at(e + 1) == '-' && is_letter(at(e + 2))));
            if (behind && ahead) return e;
        }
        if (j == n || is_tw_space(t[j])) return j;                               // the end of a word
        if (is_wp(t[j - 1]) && dashes_then_word(j)) return j;                    // before an em-dash
    }
    return n;
}

}  // namespace

size_t code_points(const std::string& s) { return decode(s).size(); }

std::vector<std::string> wrap(const std::string& text, int width, bool break_on_hyphens) {
    // munge: tabs to the next multiple of 8, then every whitespace character a space
    std::u32string t;
    {
        const std::u32string in = decode(text);
        size_t col = 0;
        for (char32_t c : in) {
            if (c == '\t') {
                const size_t k = 8 - col % 8;
                t.append(k, U' ');
                col += k;
            } else if (c == '\n' || c == '\r') {
                t.push_back(U' ');
                col = 0;
            } else {
                t.push_back(is_tw_space(c) ? U' ' : c);
                col++;
            }
        }
    }
    std::vector<std::u32string> chunks;
    for (size_t i = 0; i < t.size();) {
        size_t e;
        if (break_on_hyphens) {
            e = wordsep_end(t, i);
        } else {
            e = i;
            const bool sp = is_tw_space(t[i]);
            while (e < t.size() && is_tw_space(t[e]) == sp) e++;
        }
        chunks.push_back(t.substr(i, e - i));
        i = e;
    }
    std::reverse(chunks.begin(), chunks.end());
    std::vector<std::string> lines;
    while (!chunks.empty()) {
        std::vector<std::u32string> cur;
        size_t cur_len = 0;
        if (blank(chunks.back()) && !lines.empty()) chunks.pop_back();
        while (!chunks.empty()) {
            const size_t l = chunks.back().size();
            if (cur_len + l <= size_t(width)) {
                cur.push_back(chunks.back());
                chunks.pop_back();
                cur_len += l;
            } else {
                break;
            }
        }
        if (!chunks.empty() && chunks.back().size() > size_t(width)) {     // _handle_long_word
            const size_t space_left = width < 1 ? 1 : size_t(width) - cur_len;
            if (space_left > 0) {
                size_t end = space_left;
                std::u32string& chunk = chunks.back();
                if (break_on_hyphens && chunk.size() > space_left) {
                    const size_t h = chunk.rfind(U'-', space_left - 1);
                    if (h != std::u32string::npos && h > 0 &&
                        std::any_of(chunk.begin(), chunk.begin() + long(h), [](char32_t c) { return c != U'-'; }))
                        end = h + 1;
                }
                cur.push_back(chunk.substr(0, end));
                chunk = chunk.substr(std::min(end, chunk.size()));
            } else if (cur.empty()) {
                cur.push_back(chunks.back());
                chunks.pop_back();
            }
            cur_len = 0;
            for (const auto& c : cur) cur_len += c.size();
        }
        if (!cur.empty() && blank(cur.back())) {
            cur_len -= cur.back().size();
            cur.pop_back();
        }
        if (!cur.empty()) {
            std::u32string line;
            for (const auto& c : cur) line += c;
            lines.push_back(encode(line));
        }
    }
    return lines;
}

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (size_t i = 0; i < lines.size(); i++) out += (i ? "\n" : "") + lines[i];
    return out;
}

// ---------------------------------------------------------------- the programs' help
namespace {

// _OPT / _OPT_NODESC: '  (-x [ )--name( ])( arg( (=...))?)?' then the text after two spaces or more, or nothing
struct OptLine {
    std::string name, desc;
    bool has_desc = false;
};
std::optional<OptLine> opt_line(const std::string& line) {
    if (line.rfind("  ", 0) != 0) return std::nullopt;
    const std::u32string t = decode(line);
    size_t p = 2;
    if (p + 5 <= t.size() && t[p] == '-' && is_word(t[p + 1]) && t[p + 2] == ' ' && t[p + 3] == '[' && t[p + 4] == ' ')
        p += 5;
    if (!(p + 2 <= t.size() && t[p] == '-' && t[p + 1] == '-')) return std::nullopt;
    p += 2;
    const size_t n0 = p;
    auto name_char = [](char32_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    };
    while (p < t.size() && name_char(t[p])) p++;
    if (p == n0) return std::nullopt;
    OptLine o;
    o.name = encode(t.substr(n0, p - n0));
    auto rest_from = [&](size_t q) -> std::optional<OptLine> {   // \s{2,}(\S.*)$ or \s*$
        size_t w = q;
        while (w < t.size() && is_space(t[w])) w++;
        if (w == t.size()) {
            OptLine r = o;
            r.has_desc = false;
            return r;
        }
        if (w - q >= 2) {
            OptLine r = o;
            r.has_desc = true;
            r.desc = encode(t.substr(w));
            return r;
        }
        return std::nullopt;
    };
    // the optional ' ]', then the optional ' arg' with its optional ' (=...)', in the regex's order of trying; _OPT
    // (with a description) before _OPT_NODESC
    std::vector<size_t> ends;
    std::vector<size_t> after_bracket = {p};
    if (t.compare(p, 2, U" ]") == 0) after_bracket.insert(after_bracket.begin(), p + 2);
    for (size_t b : after_bracket) {
        if (t.compare(b, 4, U" arg") == 0) {
            const size_t a = b + 4;
            if (t.compare(a, 3, U" (=") == 0) {
                const size_t close = t.find(U')', a + 3);
                if (close != std::u32string::npos) ends.push_back(close + 1);
            }
            ends.push_back(a);
        }
        ends.push_back(b);
    }
    for (bool want_desc : {true, false})
        for (size_t q : ends)
            if (auto r = rest_from(q); r && r->has_desc == want_desc) return r;
    return std::nullopt;
}

std::string strip(const std::string& s) {
    const std::u32string t = decode(s);
    size_t a = 0, b = t.size();
    while (a < b && is_space(t[a])) a++;
    while (b > a && is_space(t[b - 1])) b--;
    return encode(t.substr(a, b - a));
}

}  // namespace

std::map<std::string, std::string> parse_help(const std::string& text) {
    std::map<std::string, std::string> out;
    std::string cur;
    long col = 0;
    // str.splitlines: \n, \r\n, \r (and a few rarer breaks the help never has)
    std::vector<std::string> lines;
    {
        std::string l;
        for (size_t i = 0; i < text.size(); i++) {
            const char c = text[i];
            if (c == '\n' || c == '\r') {
                lines.push_back(l);
                l.clear();
                if (c == '\r' && i + 1 < text.size() && text[i + 1] == '\n') i++;
            } else {
                l.push_back(c);
            }
        }
        if (!l.empty()) lines.push_back(l);
    }
    for (const std::string& line : lines) {
        const auto m = opt_line(line);
        if (m && m->has_desc) {
            cur = "--" + m->name;
            const std::u32string lt = decode(line), dt = decode(m->desc);
            col = long(lt.find(dt));
            out[cur] = strip(m->desc);
            continue;
        }
        if (m) {
            cur = "--" + m->name;
            col = -1;
            out[cur] = "";
            continue;
        }
        const std::u32string lt = decode(line);
        const bool has_text = !strip(line).empty();
        bool head_blank = true;
        if (col >= 0)
            for (long k = 0; k < col && k < long(lt.size()); k++)
                if (!is_space(lt[size_t(k)])) head_blank = false;
        if (!cur.empty() && has_text && (col < 0 || head_blank)) {
            if (col < 0) {
                size_t k = 0;
                while (k < lt.size() && is_space(lt[k])) k++;
                col = long(k);
            }
            out[cur] = strip(out[cur] + " " + strip(line));
        } else if (!has_text || line.rfind(" ", 0) != 0) {
            cur.clear();
        }
    }
    return out;
}

const std::map<std::string, std::string>& flag_help(const std::string& binary) {
    static std::mutex mu;
    static std::map<std::string, std::map<std::string, std::string>> cache;
    static const std::map<std::string, std::string> none;
    const std::string exe = jobs::detail::join(jobs::places().repo, binary);
    struct stat st {};
    if (::stat(exe.c_str(), &st) != 0) return none;
#ifdef __APPLE__
    const long long ns = (long long)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
    const long long ns = (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
#endif
    const std::string key = exe + ":" + std::to_string(ns);
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it == cache.end()) {
        const auto out = run_capture({exe, "--full-help"}, 20.0);
        it = cache.emplace(key, out ? parse_help(*out) : std::map<std::string, std::string>{}).first;
    }
    return it->second;
}

std::string plain_help(const std::string& text) {
    std::u32string t = decode(text), a;
    // (?<![\w-])--(?=[A-Za-z]) -> ''
    for (size_t i = 0; i < t.size();) {
        const bool alpha_next = i + 2 < t.size() && ((t[i + 2] >= 'A' && t[i + 2] <= 'Z') || (t[i + 2] >= 'a' && t[i + 2] <= 'z'));
        if (t[i] == '-' && i + 1 < t.size() && t[i + 1] == '-' && alpha_next &&
            !(i > 0 && (is_word(t[i - 1]) || t[i - 1] == '-'))) {
            i += 2;
            continue;
        }
        a.push_back(t[i++]);
    }
    // (?<=\w)--(?=\w) -> '–'
    std::u32string b;
    for (size_t i = 0; i < a.size();) {
        if (a[i] == '-' && i + 2 < a.size() && a[i + 1] == '-' && i > 0 && is_word(a[i - 1]) && is_word(a[i + 2])) {
            b.push_back(U'–');
            i += 2;
            continue;
        }
        b.push_back(a[i++]);
    }
    auto replace_all = [](std::string s, const std::string& from, const std::string& to) {
        for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
        return s;
    };
    return replace_all(replace_all(encode(b), " -- ", " \u2014 "), "--", "\u2014");
}

std::string first_sentence(const std::string& text) {
    static const char* const not_an_end[] = {"e.g.", "i.e.", "cf.", "vs.", "etc.", "approx."};
    const std::u32string t = decode(text);
    for (size_t i = 0; i < t.size(); i++) {
        if (t[i] != '.' && t[i] != '!' && t[i] != '?') continue;
        size_t k = i + 1;
        while (k < t.size() && is_space(t[k])) k++;
        if (k == i + 1 || k >= t.size() || !((t[k] >= 'A' && t[k] <= 'Z') || t[k] == '(')) continue;
        std::string head = encode(t.substr(0, i + 1)), low = head;
        for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
        bool exempt = false;
        for (const char* e : not_an_end) {
            const std::string es(e);
            if (low.size() >= es.size() && low.compare(low.size() - es.size(), es.size(), es) == 0) exempt = true;
        }
        if (!exempt) return head;
    }
    return text;
}

std::string shorten(const std::string& text, int width, int lines) {
    const std::string first = first_sentence(text);
    std::vector<std::string> w = wrap(first, width, false);
    if (int(w.size()) > lines) {
        w = wrap(first, width - 2, false);
        w.resize(size_t(lines));
        std::u32string last = decode(w.back());
        while (!last.empty() && (last.back() == ' ' || last.back() == ',' || last.back() == ';' || last.back() == ':' ||
                                 last.back() == '('))
            last.pop_back();
        w.back() = encode(last) + " …";
    }
    return join_lines(w);
}

namespace {
struct OptionText {
    const char *key, *label, *flag;
};
const OptionText kOptionText[] = {
    {"vertex_mass", "Tetrahedron masses from the particles (needed for TNG initial conditions)", "--ps-vertex-mass"},
    {"caustics", "Mark caustics: folds and how many axes collapsed", "--ps-caustics"},
    {"caustic_cusps", "Also mark cusps and swallowtails (slower, CPU)", "--ps-caustic-cusps"},
    {"sample_points", "Also evaluate the fields at these points", "--sample-points"},
    {"window", "Deposit only this window of the grid", "--grid-window"},
    {"halo_release", "Release halo interiors above this density (rho/rho_bar; off = never)", "--ps-halo-release"},
    {"per_stream", "The point values stream by stream (ragged files)", "--ps-per-stream"},
    {"per_stream_ids", "... with each stream's tetrahedron particle IDs", "--ps-per-stream-ids"},
    {"slice_vel_grad", "Velocity gradient at each slice point (divergence, shear, vorticity maps)", "--pts-vel-grad"},
    {"run_mode", "Machine use", "--run-mode"},
    {"alpha_shape",
     "Alpha shape: drop Lagrangian tetrahedra wider than this many mean particle spacings (0 keeps the whole convex "
     "hull)",
     "--ps-alpha-shape"},
    {"periodic", "The box is periodic (a cosmological simulation)", "--periodic"},
    {"scalar", "Also interpolate a per-particle value", "--scalar-dataset"},
};
const OptionText* option_text(const std::string& key) {
    for (const auto& o : kOptionText)
        if (key == o.key) return &o;
    return nullptr;
}
std::string flag_text(const std::string& key, const std::string& binary) {
    const OptionText* o = option_text(key);
    if (!o) return "";
    const auto& h = flag_help(binary);
    auto it = h.find(o->flag);
    return plain_help(it == h.end() ? "" : it->second);
}
}  // namespace

std::string tooltip(const std::string& key, const std::string& binary, int width) {
    if (!option_text(key)) return "";
    return join_lines(wrap(flag_text(key, binary), width));
}

std::string short_tooltip(const std::string& key, const std::string& binary, int width, int lines) {
    if (!option_text(key)) return "";
    return shorten(flag_text(key, binary), width, lines);
}

int tip_lines(const std::string& text) {
    if (text.empty()) return 0;
    int n = 0;
    size_t a = 0;
    for (;;) {
        const size_t b = text.find('\n', a);
        n += std::max<int>(1, int(wrap(text.substr(a, b == std::string::npos ? std::string::npos : b - a), kTipWidth).size()));
        if (b == std::string::npos) break;
        a = b + 1;
    }
    return n;
}

// ---------------------------------------------------------------- labels
std::string label(const std::string& key) {
    const OptionText* o = option_text(key);
    return o ? o->label : "";
}

std::string ui(const std::string& key) {
    static const std::map<std::string, std::string> labels = {
        {"preset", "Start from a preset"},
        {"estimator", "Estimator"},
        {"estimator_quality", "Estimator and quality"},
        {"quality_grid", "Quality and grid"},
        {"quality", "Quality"},
        {"fields", "Fields"},
        {"ps_options", "Phase space"},
        {"slice", "Hi-res slice (point evaluation)"},
        {"more", "More"},
        {"select_all", "All"},
        {"select_none", "None"},
        {"select_not_run", "Not yet run"},
        {"select_sliced", "Sliced"},
        {"select_with_grids", "With grids"},
        {"select_not_merged", "Not merged"},
        {"save_preset", "Save as preset…"},
        {"delete_preset", "Delete"},
        {"choose_preset", "choose a preset"},
        {"setup", "Setup…"},
    };
    auto it = labels.find(key);
    return it == labels.end() ? "" : it->second;
}

std::string field_label(const std::string& name, const std::string& fallback) {
    static const std::map<std::string, std::string> labels = {
        {"density", "density ρ/ρ̄"}, {"streams", "stream count"}, {"hidden_streams", "hidden streams"},
        {"velocity", "velocity"}, {"divergence", "velocity divergence"}, {"vorticity", "vorticity"},
        {"shear", "shear"}, {"gradient", "velocity gradient"}, {"mass_flux_divergence", "mass flux divergence"},
        {"dispersion", "velocity dispersion"}, {"dispersion_tensor", "dispersion tensor"},
        {"caustic", "caustic (fold) cells"}, {"caustic_class", "caustic class"}, {"tet_touch", "tetrahedra touching"},
        {"tweb", "T-web class"}, {"tweb_eigenvalues", "T-web eigenvalues"}, {"vweb", "V-web class"},
        {"vweb_eigenvalues", "V-web eigenvalues"}, {"scalar", "per-particle scalar"},
        {"scalar_gradient", "scalar gradient"}, {"velocity_std", "velocity spread in the cell"},
    };
    const std::string base = name.size() >= 2 && name.compare(name.size() - 2, 2, "_a") == 0
                                 ? name.substr(0, name.size() - 2)
                                 : name;
    auto it = labels.find(base);
    return it == labels.end() ? fallback : it->second;
}

std::string hint(const std::string& level, const std::string& msg, std::string* level_out) {
    static const std::pair<const char*, const char*> hints[] = {
        {"no snapshots selected", "tick the snapshots to run"},
        {"no simulation selected", "choose a simulation"},
        {"no simulations selected", "tick the simulations to run"},
        {"no figure sets selected", "tick the figure sets to draw"},
        {"no simulation named", "name the simulation to download"},
        {"nothing selected to download or merge", "tick what to download or merge"},
        {"no snapshot file chosen", "choose your snapshot file"},
        {"nothing to run", "choose what to run"},
    };
    if (level == "error")
        for (const auto& [key, text] : hints)
            if (msg.rfind(key, 0) == 0) {
                *level_out = "hint";
                return std::string(text) + msg.substr(std::string(key).size());
            }
    *level_out = level;
    return msg;
}

// ---------------------------------------------------------------- runspec.py's text tables
const std::vector<std::pair<std::string, std::string>>& ps_fields() {
    static const std::vector<std::pair<std::string, std::string>> f = {
        {"density_a", "density"},       {"velocity_a", "velocity"}, {"gradient_a", "velocity gradient"},
        {"divergence_a", "divergence"}, {"shear_a", "shear"},       {"vorticity_a", "vorticity"},
        {"dispersion_a", "velocity dispersion"}, {"tweb_a", "T-web"}, {"vweb_a", "V-web"},
    };
    return f;
}

std::string quality_tip(const std::string& q) {
    return q == "fast" ? "Quicker, less correct: for a first look" : "Slower, exact: the default";
}

std::string quality_text(const std::string& estimator, const std::string& q) {
    if (estimator == "ps")
        return q == "fast" ? "One sample per cell: quick, with noisy per-cell values (smooth before use)."
                           : "Each tetrahedron's exact share of each cell; exact derivatives of the mean flow.";
    return q == "fast" ? "A Monte-Carlo mean of the cell; derivatives stay exact." : "The exact cell average.";
}

const char* const kQualityTextPsFastSamples =
    "Sampled at the Advanced count per cell axis: a smoother cell average, more time.";

std::string favor_tip(const std::string& f) {
    if (f == "speed")
        return "The CPU and the GPU together: the GPU deposits some partitions in float32 (cells ~3e-5 rms\n"
               "off Accuracy); slower than Accuracy on the TNG windows";
    return "The CPU alone, in double precision: the exact field up to the output's rounding,\n"
           "the same bytes on every computer, and the quicker one on the TNG windows (the default)";
}

std::string output_name(const std::string& o) { return o == "stack" ? "Slice stack" : "Grid files"; }

std::string output_tip(const std::string& o) {
    if (o == "stack")
        return "PS-DTFE's fields written slice by slice into a stack folder:\n"
               "4096³ fits in memory, a stopped stack continues, Explore's Hi-res slice opens it";
    return "The run scripts' grid files: the whole grid in memory at once (the default)";
}

const std::vector<Choice>& stack_methods() {
    static const std::vector<Choice> m = {
        {"exact", "Exact cell averages",
         "Every pixel the exact average over its cell (mass conserved): PS-DTFE runs on a few slices at a time"},
        {"point", "Point values",
         "The fields AT every pixel's centre, from the snapshot's tessellation: built once (as long as a grid run), "
         "then each slice is a request"},
    };
    return m;
}

std::pair<std::string, std::string> run_mode_text(const std::string& mode) {
    if (mode == "gentle")
        return {"Gentle: the machine stays fully usable",
                "Half the performance cores and short GPU buffers, and on Linux a lower priority:\n"
                "the machine stays usable while the run takes what is left."};
    if (mode == "performance")
        return {"Performance: the fastest run",
                "Every core and long GPU buffers; an Exact phase-space run split into partitions\n"
                "also deposits on the free cores. The programs' default inside a batch job."};
    return {"Balanced: most of the machine (the default)",
            "The performance cores less a quarter and short GPU buffers:\nthe display never waits on the GPU."};
}

const std::vector<std::pair<int64_t, std::string>>& input_types() {
    static const std::vector<std::pair<int64_t, std::string>> t = {
        {105, "Gadget HDF5 (.hdf5)"},
        {101, "Gadget binary (type 1/2)"},
        {111, "Text: x y z mass per line"},
        {112, "Text: x y z per line"},
    };
    return t;
}

std::string dim_text(int dim) {
    return dim == 2 ? "2D: a snapshot in a plane (two-column coordinates; the 2D programs, CPU only)" : "3D";
}

std::string precision_text(const std::string& p) {
    return p == "double" ? "double precision: positions and fields in float64 from the input read onward, about "
                           "twice the memory"
                         : "single precision (the default)";
}

std::string per_text(const std::string& per) {
    if (per == "snapshot") return "one call per selected snapshot";
    if (per == "series") return "one call for all selected snapshots";
    if (per == "sim") return "one call per simulation";
    return "";
}

// ---------------------------------------------------------------- presets
const char* const kPresetKeys[8] = {"grid",           "quality",        "fields",   "caustics", "caustic_cusps",
                                    "slice_plane",    "slice_vel_grad", "estimator"};

const std::vector<std::pair<std::string, Preset>>& builtin_presets() {
    static const std::vector<std::pair<std::string, Preset>> p = [] {
        auto production = [] { return json::array{"density_a", "velocity_a", "divergence_a", "shear_a"}; };
        std::vector<std::pair<std::string, Preset>> v;
        v.push_back({"Quick look",
                     {"Fast, 128³ grid, density and velocity only: a first look, to check that everything works",
                      json::object{{"grid", 128},
                                   {"quality", "fast"},
                                   {"fields", json::array{"density_a", "velocity_a"}},
                                   {"caustics", false},
                                   {"caustic_cusps", false},
                                   {"slice_plane", ""}}}});
        v.push_back({"Standard",
                     {"Exact, 512³ grid, the production fields (density, velocity, divergence, shear)",
                      json::object{{"grid", 512},
                                   {"quality", "exact"},
                                   {"fields", production()},
                                   {"caustics", false},
                                   {"caustic_cusps", false},
                                   {"slice_plane", ""}}}});
        v.push_back({"Publication",
                     {"Standard plus the caustic stratification and a hi-res point-evaluated slice on the largest "
                      "image plane of the simulation, for figures",
                      json::object{{"grid", 512},
                                   {"quality", "exact"},
                                   {"fields", production()},
                                   {"caustics", true},
                                   {"caustic_cusps", false},
                                   {"slice_plane", "largest"},
                                   {"slice_vel_grad", true}}}});
        return v;
    }();
    return p;
}

bool is_builtin(const std::string& name) {
    for (const auto& [n, _] : builtin_presets())
        if (n == name) return true;
    return false;
}

std::vector<std::string> preset_names(const json::object& user) {
    std::vector<std::string> out;
    for (const auto& [n, _] : builtin_presets()) out.push_back(n);
    for (const auto& kv : user)
        if (!is_builtin(std::string(kv.key()))) out.emplace_back(kv.key());
    return out;
}

std::optional<Preset> preset(const std::string& name, const json::object& user) {
    for (const auto& [n, p] : builtin_presets())
        if (n == name) return p;
    if (const json::value* v = user.if_contains(name); v && v->is_object()) return Preset{"your own preset", v->as_object()};
    return std::nullopt;
}

json::object capture(const json::object& spec_dict) {
    json::object out;
    for (const char* k : kPresetKeys)
        if (const json::value* v = spec_dict.if_contains(k)) out[k] = *v;
    return out;
}

namespace {
// Python's ==, for the values a preset holds: numbers (and bools) by value, the rest as JSON
bool py_equal(const json::value& a, const json::value& b) {
    auto number = [](const json::value& v, double& out) {
        if (v.is_int64()) return out = double(v.as_int64()), true;
        if (v.is_uint64()) return out = double(v.as_uint64()), true;
        if (v.is_double()) return out = v.as_double(), true;
        if (v.is_bool()) return out = v.as_bool() ? 1.0 : 0.0, true;
        return false;
    };
    double x, y;
    if (number(a, x) && number(b, y)) return x == y;
    if (a.is_array() && b.is_array()) {
        const auto &p = a.as_array(), &q = b.as_array();
        if (p.size() != q.size()) return false;
        for (size_t i = 0; i < p.size(); i++)
            if (!py_equal(p[i], q[i])) return false;
        return true;
    }
    return a == b;
}
}  // namespace

std::vector<std::string> apply_preset(json::object& spec_dict, const json::object& settings,
                                      const std::vector<std::string>& planes) {
    std::vector<std::string> changed;
    const json::object known = spec_dict;
    for (const auto& kv : settings) {
        const std::string k(kv.key());
        if (std::find_if(std::begin(kPresetKeys), std::end(kPresetKeys), [&](const char* p) { return k == p; }) ==
                std::end(kPresetKeys) ||
            !known.contains(k))
            continue;
        json::value v = kv.value();
        if (k == "slice_plane" && v.is_string() && v.as_string() == "largest") {
            std::string best;
            long long best_size = -1;
            for (const auto& p : planes) {
                struct stat st {};
                const long long size = ::stat(p.c_str(), &st) == 0 ? (long long)st.st_size : 0;
                if (size > best_size) best = p, best_size = size;     // (max keeps the first of equal sizes)
            }
            v = json::string(best);
        }
        if (!py_equal(known.at(k), v)) {
            spec_dict[k] = v;
            changed.push_back(k);
        }
    }
    return changed;
}

}  // namespace lamina::texts
