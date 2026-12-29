#include "quijote.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "../../posix_compat.h"
#include "../base/ascii.h"
#include "../base/util.h"

namespace lamina::quijote {

namespace {
constexpr Params kFiducial{0.3175, 0.049, 0.6711, 0.9624, 0.834, 0, -1};
constexpr Params with(double Params::* what, double v) {
    Params p = kFiducial;
    p.*what = v;
    return p;
}
std::string url_quoted(const std::string& s) {
    std::string out;
    char b[8];
    for (const unsigned char c : s)
        if (ascii::alnum(char(c)) || c == '-' || c == '_' || c == '.' || c == '~') out += char(c);
        else std::snprintf(b, sizeof b, "%%%02X", c), out += b;
    return out;
}
}  // namespace

std::string shell_quoted(const std::string& s) {
#ifdef _WIN32                    // (PowerShell, cmd and bash read this one alike)
    if (s.find('\'') != std::string::npos && s.find_first_of("$`") == std::string::npos) return "\"" + s + "\"";
#endif
    std::string out = "'";
    for (const char c : s) out += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return out + "'";
}

std::string globus_path(const std::string& folder) {
    const std::string drive = lamina_drive(folder);
    return drive.empty() ? folder : "/" + drive.substr(0, 1) + folder.substr(2);
}

// quijote-simulations.readthedocs.io, "Types" (read 22 December 2026). fiducial_LR is 256^3 in the paper, 512 in that
// table; the converter takes every number it can from the files themselves.
const std::vector<Set>& sets() {
    using P = Params;
    static const char *const k2 = "2LPT", *const kZ = "Zel'dovich";
    static const std::vector<Set> all = {
        {"fiducial", 512, "15000, and 500 paired fixed", k2, kFiducial, false, "Planck 2018-like"},
        {"fiducial_HR", 1024, "100", k2, kFiducial, false, "high resolution"},
        {"fiducial_LR", 256, "1000", k2, kFiducial, false, "low resolution"},
        {"fiducial_ZA", 512, "500", kZ, kFiducial, false, "the start for w, Mnu, DC and fR"},
        {"Om_p", 512, "500, and 500 paired fixed", k2, with(&P::omega_m, 0.3275)},
        {"Om_m", 512, "500, and 500 paired fixed", k2, with(&P::omega_m, 0.3075)},
        {"Ob_p", 512, "500 paired fixed", k2, with(&P::omega_b, 0.050)},
        {"Ob_m", 512, "500 paired fixed", k2, with(&P::omega_b, 0.048)},
        {"Ob2_p", 512, "500, and 500 paired fixed", k2, with(&P::omega_b, 0.051)},
        {"Ob2_m", 512, "500, and 500 paired fixed", k2, with(&P::omega_b, 0.047)},
        {"h_p", 512, "500, and 500 paired fixed", k2, with(&P::h, 0.6911)},
        {"h_m", 512, "500, and 500 paired fixed", k2, with(&P::h, 0.6511)},
        {"ns_p", 512, "500, and 500 paired fixed", k2, with(&P::n_s, 0.9824)},
        {"ns_m", 512, "500, and 500 paired fixed", k2, with(&P::n_s, 0.9424)},
        {"s8_p", 512, "500, and 500 paired fixed", k2, with(&P::sigma8, 0.849)},
        {"s8_m", 512, "500, and 500 paired fixed", k2, with(&P::sigma8, 0.819)},
        {"Mnu_p", 512, "500, and 500 paired fixed", kZ, with(&P::m_nu, 0.1), false, "512^3 neutrinos left out"},
        {"Mnu_pp", 512, "500, and 500 paired fixed", kZ, with(&P::m_nu, 0.2), false, "512^3 neutrinos left out"},
        {"Mnu_ppp", 512, "500, and 500 paired fixed", kZ, with(&P::m_nu, 0.4), false, "512^3 neutrinos left out"},
        {"w_p", 512, "500", kZ, with(&P::w, -1.05)},
        {"w_m", 512, "500", kZ, with(&P::w, -0.95)},
        {"DC_p", 512, "500", kZ, kFiducial, false, "separate universe, delta_b = +0.035: the files give its cosmology"},
        {"DC_m", 512, "500", kZ, kFiducial, false, "separate universe, delta_b = -0.035: the files give its cosmology"},
        {"LC_p", 512, "500", k2, kFiducial, false, "f_NL local +100"},
        {"LC_m", 512, "500", k2, kFiducial, false, "f_NL local -100"},
        {"EQ_p", 512, "500", k2, kFiducial, false, "f_NL equilateral +100"},
        {"EQ_m", 512, "500", k2, kFiducial, false, "f_NL equilateral -100"},
        {"OR_CMB_p", 512, "500", k2, kFiducial, false, "f_NL orthogonal (CMB) +100"},
        {"OR_CMB_m", 512, "500", k2, kFiducial, false, "f_NL orthogonal (CMB) -100"},
        {"OR_LSS_p", 512, "500", k2, kFiducial, false, "f_NL orthogonal (LSS) +100"},
        {"OR_LSS_m", 512, "500", k2, kFiducial, false, "f_NL orthogonal (LSS) -100"},
        {"ODD_p", 512, "500", k2, kFiducial, false, "parity violation, p_NL +1e6"},
        {"ODD_m", 512, "500", k2, kFiducial, false, "parity violation, p_NL -1e6"},
        {"fR_p", 512, "500", kZ, kFiducial, false, "f(R) gravity, f_R0 = -5e-7"},
        {"fR_pp", 512, "500", kZ, kFiducial, false, "f(R) gravity, f_R0 = -5e-6"},
        {"fR_ppp", 512, "500", kZ, kFiducial, false, "f(R) gravity, f_R0 = -5e-5"},
        {"fR_pppp", 512, "500", kZ, kFiducial, false, "f(R) gravity, f_R0 = -5e-4"},
        {"latin_hypercube", 512, "2000, and 2000 fixed (NCV_X)", k2, P{}, true, "Om, Ob, h, ns, s8 differ from run to run"},
        {"latin_hypercube_HR", 1024, "2000", k2, P{}, true, "Om, Ob, h, ns, s8 differ from run to run"},
        {"latin_hypercube_nwLH", 512, "2000", kZ, P{}, true, "Om, Ob, h, ns, s8, Mnu, w differ from run to run; 512^3 neutrinos left out"},
        {"latin_hypercube_LC", 512, "1000", k2, kFiducial, false, "f_NL local differs from run to run; 46 snapshots"},
        {"latin_hypercube_EQ", 512, "1000", k2, P{}, true, "Om, Ob, h, ns, s8, f_NL equilateral differ from run to run; 46 snapshots"},
        {"BSQ", 512, "32768", k2, P{}, true, "Big Sobol Sequence; snap_006 is z = 1, snap_010 z = 0"},
        {"SB7", 512, "2048", kZ, P{}, true, "f(R) gravity; neutrinos left out"},
    };
    return all;
}

const Set* find_set(const std::string& name) {
    for (const auto& s : sets())
        if (name == s.name) return &s;
    return nullptr;
}

const std::vector<std::pair<int, double>>& snapshots() {
    static const std::vector<std::pair<int, double>> all = {{0, 3.0}, {1, 2.0}, {2, 1.0}, {3, 0.5}, {4, 0.0}};
    return all;
}

bool standard_snapshots(const std::string& c) { return c != "BSQ" && c != "latin_hypercube_LC" && c != "latin_hypercube_EQ"; }

std::string download_folder(const std::string& data_root) { return lamina_in(data_root, "Quijote/download"); }

Download download(const std::string& cosmology, const std::string& realization, const std::vector<int>& snaps, bool ics,
                  const std::string& into) {
    Download d;
    const Set* set = find_set(cosmology);
    const std::string base = "/Snapshots/" + cosmology + "/" + realization + "/";
    char b[32];
    if (standard_snapshots(cosmology))
        for (const int s : snaps) {
            std::snprintf(b, sizeof b, "snapdir_%03d/", s);
            d.folders.push_back(base + b);
        }
    if (ics) d.folders.push_back(base + "ICs/");
    d.url = "https://app.globus.org/file-manager?origin_id=" + std::string(kCollection) + "&origin_path=" + url_quoted(base);
    d.into = lamina_in(lamina_slashes(into), cosmology) + "/" + realization;
#ifdef _WIN32                    // PowerShell's words
    d.commands.push_back("$HERE = globus endpoint local-id");
    auto to = [](const std::string& p) {
        std::string q;
        for (const char c : p) q += (c == '$' || c == '`' ? "`" : "") + std::string(1, c);
        return "\"${HERE}:" + q + "\"";
    };
#else
    d.commands.push_back("HERE=\"$(globus endpoint local-id)\"");
    auto to = [](const std::string& p) { return "\"$HERE\":" + shell_quoted(p); };
#endif
    for (const auto& f : d.folders)
        d.commands.push_back("globus transfer --recursive " + std::string(kCollection) + ":" + f + " " + to(globus_path(d.into) + "/" + f.substr(base.size())));
    const double n = set ? set->n : 512, all = 28 * n * n * n / 1e9;
    const bool nu = cosmology.rfind("Mnu", 0) == 0 || cosmology == "latin_hypercube_nwLH" || cosmology == "SB7";
    d.gb = (nu ? 2 : 1) * all * (double(snaps.size()) / 2.5 + (ics ? 1 : 0));
    return d;
}

std::string sim_name(const std::string& cosmology, const std::string& realization) {
    return "Quijote-" + cosmology + "-" + realization;
}

std::pair<int, double> tng_snapshot(double z) {
    // IllustrisTNG's 100 outputs (its data release's table; python/dtfelib/config.py keeps the ones Lamina's figures use)
    static const double kZ[100] = {
        20.05, 14.99, 11.98, 10.98, 10.00, 9.39, 9.00, 8.45, 8.01, 7.60, 7.24, 7.01, 6.49, 6.01, 5.85, 5.53, 5.23,
        5.00,  4.66,  4.43,  4.18,  4.01,  3.71, 3.49, 3.28, 3.01, 2.90, 2.73, 2.58, 2.44, 2.32, 2.21, 2.10, 2.00,
        1.90,  1.82,  1.74,  1.67,  1.60,  1.53, 1.50, 1.41, 1.36, 1.30, 1.25, 1.21, 1.15, 1.11, 1.07, 1.04, 1.00,
        0.95,  0.92,  0.89,  0.85,  0.82,  0.79, 0.76, 0.73, 0.70, 0.68, 0.64, 0.62, 0.60, 0.58, 0.55, 0.52, 0.50,
        0.48,  0.46,  0.44,  0.42,  0.40,  0.38, 0.36, 0.35, 0.33, 0.31, 0.30, 0.27, 0.26, 0.24, 0.23, 0.21, 0.20,
        0.18,  0.17,  0.15,  0.14,  0.13,  0.11, 0.10, 0.08, 0.07, 0.06, 0.05, 0.03, 0.02, 0.01, 0.00};
    int best = 99;
    for (int i = 0; i < 100; i++)
        if (std::abs(std::log((1 + kZ[i]) / (1 + z))) < std::abs(std::log((1 + kZ[best]) / (1 + z)))) best = i;
    return {best, kZ[best]};
}

bool read_params(const std::string& file, Params& p) {
    std::ifstream f(file);
    std::string line;
    while (std::getline(f, line)) {
        const auto at = line.find_first_not_of(" \t\r");
        if (at == std::string::npos || line[at] == '#') continue;
        std::istringstream in(line);
        std::vector<double> v;
        for (double x; in >> x;) v.push_back(x);
        if (v.size() < 5) return false;
        const auto in_range = [](double x, double lo, double hi) { return x >= lo && x <= hi; };
        if (!in_range(v[0], 0.05, 0.6) || !in_range(v[1], 0.01, 0.1) || !in_range(v[2], 0.4, 1) || !in_range(v[3], 0.7, 1.3) ||
            !in_range(v[4], 0.4, 1.2))
            return false;
        p = Params{v[0], v[1], v[2], v[3], v[4], v.size() > 5 && in_range(v[5], 0, 2) ? v[5] : 0,
                   v.size() > 6 && in_range(v[6], -2, -0.3) ? v[6] : -1};
        return true;
    }
    return false;
}

}  // namespace lamina::quijote
