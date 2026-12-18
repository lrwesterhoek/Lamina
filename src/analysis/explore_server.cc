// The Explore tab's tessellation server, Qt-free (explore_server.h).
#include "explore_server.h"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <sstream>
#include <stdexcept>

#include "jobs.h"
#include "util.h"

extern char** environ;

namespace lamina::explore {

namespace fs = std::filesystem;

namespace {

std::string commas(int64_t v) {
    std::string s = std::to_string(v < 0 ? -v : v), out;
    for (size_t i = 0; i < s.size(); i++) {
        if (i && (s.size() - i) % 3 == 0) out += ',';
        out += s[i];
    }
    return (v < 0 ? "-" : "") + out;
}

std::string fixed(double v, int digits) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", digits, v);
    return b;
}

std::string strip(const std::string& s) {
    const char* ws = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

std::vector<std::string> lines_of(const std::string& s) {     // str.splitlines()
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (c == '\n' || c == '\r') {
            out.push_back(cur);
            cur.clear();
            if (c == '\r' && i + 1 < s.size() && s[i + 1] == '\n') i++;
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// the first 'n' characters (UTF-8 code points) of 's', and whether it was longer
std::string first_chars(const std::string& s, size_t n, bool* cut = nullptr) {
    size_t count = 0, i = 0;
    for (; i < s.size(); i++) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
            if (count == n) break;
            count++;
        }
    }
    if (cut) *cut = i < s.size();
    return s.substr(0, i);
}

std::string signal_name(int sig) {
    switch (sig) {
        case SIGHUP: return "SIGHUP";
        case SIGINT: return "SIGINT";
        case SIGQUIT: return "SIGQUIT";
        case SIGILL: return "SIGILL";
        case SIGTRAP: return "SIGTRAP";
        case SIGABRT: return "SIGABRT";
        case SIGBUS: return "SIGBUS";
        case SIGFPE: return "SIGFPE";
        case SIGKILL: return "SIGKILL";
        case SIGUSR1: return "SIGUSR1";
        case SIGSEGV: return "SIGSEGV";
        case SIGUSR2: return "SIGUSR2";
        case SIGPIPE: return "SIGPIPE";
        case SIGALRM: return "SIGALRM";
        case SIGTERM: return "SIGTERM";
        case SIGXCPU: return "SIGXCPU";
        case SIGXFSZ: return "SIGXFSZ";
        default: return "signal " + std::to_string(sig);
    }
}

std::string expand_user(const std::string& p) {
    if (p == "~" || starts_with(p, "~/")) {
        const char* h = std::getenv("HOME");
        if (h && *h) return std::string(h) + p.substr(1);
    }
    return p;
}

std::string vec_text(const double* a, int n, int digits) {
    std::string s = "(";
    for (int i = 0; i < n; i++) s += (i ? ", " : "") + fixed(a[i], digits);
    return s + ")";
}

}  // namespace

std::string commas_text(int64_t v) { return commas(v); }

ServerPlan server_plan(const OutputSet& o, const ServerInputs& in) {
    ServerPlan p;
    const OutputSet& run = o.parent ? *o.parent : o;
    p.kw = server_settings(run, in.snapshot, in.ics, in.ic_roots);
    const std::string typed = strip(in.cache_dir);
    p.cache_dir = expand_user(typed.empty() ? default_cache_dir(run.dir, in.scratch) : typed);
    if (!p.kw) return p;
    p.problem = ics_problem(p.kw, run.sim);
    const ServerSettings& kw = *p.kw;
    const bool ps = kw.phase_space;
    QueryServerOptions& q = p.opts;
    q.binary = (fs::path(in.repo) / jobs::binary_name(ps ? "ps" : "dtfe", "single", kw.dim)).generic_string();
    q.snapshot = kw.snapshot;
    q.phase_space = ps;
    q.dim = kw.dim;
    q.periodic = kw.periodic;
    q.input_type = kw.input_type;
    if (kw.mpc_unit) q.mpc_unit = py_float_repr(*kw.mpc_unit);
    q.lagrangian_input = kw.lagrangian_input;
    q.options = kw.options;
    // ServerMixin.server_kwargs: the streams with their Lagrangian positions and the fold flags (PS-DTFE), the velocity
    // gradients, the folder, a verbose log with the build's progress, the balanced run mode beside the app, flat meshes
    q.per_stream = ps;
    q.lagrangian_positions = ps;
    q.caustics = ps;
    q.velocity_gradient = true;
    q.tessellation_cache = p.cache_dir;
    q.verbose = 1;
    q.progress = true;
    q.run_mode = "balanced";
    q.flat_mesh = ps && in.flat_mesh;
    // chart-independent tet masses as the output's own run took them: a custom run's recorded choice, else (TNG) on
    // with the converted ICs as the Lagrangian input
    const auto side = run.sidecar();
    bool vertex_mass = !kw.lagrangian_input.empty();
    if (side) {
        const json::value* v = side->if_contains("vertex_mass");
        vertex_mass = v && ((v->is_bool() && v->as_bool()) || (v->is_number() && v->to_number<double>() != 0) ||
                            (v->is_string() && !v->as_string().empty()));
    }
    if (ps && vertex_mass && std::find(q.options.begin(), q.options.end(), "--ps-vertex-mass") == q.options.end())
        q.options.push_back("--ps-vertex-mass");
    if (in.partition > 0) q.partition = in.partition;
    q.peculiar = true;
    // the device pinned to the program's pick (runspec.gpu_pin_env(None)): LAMINA_GPU=auto over this environment
    for (char** e = environ; e && *e; e++) {
        const std::string s(*e);
        if (!starts_with(s, "LAMINA_GPU=") && !starts_with(s, "DTFE_GPU=")) p.env.push_back(s);   // (and its old name)
    }
    p.env.push_back("LAMINA_GPU=auto");
    return p;
}

QueryServerOptions ServerPlan::options() const {
    QueryServerOptions o = opts;
    o.env = &env;
    return o;
}

TessState tess_state(const ServerPlan& p) {
    if (!p.kw) return {};
    return tessellation_state(p.cache_dir, p.kw->snapshot, p.kw->lagrangian_input, std::nullopt, p.kw->phase_space);
}

bool tess_quick(const ServerPlan& p, double ram_bytes) {
    if (!p.ok()) return false;
    if (tess_state(p).ready) return true;
    const auto cost = server_cost(p.kw->snapshot, p.kw->phase_space, ram_bytes);
    return cost && !cost->split;
}

std::string tessellation_text(const ServerPlan& p, double ram_bytes) {
    if (!p.kw) return kNoSnapshotText;
    if (!p.problem.empty()) return p.problem;
    const TessState st = tess_state(p);
    const std::string gb = double(st.bytes) >= 1e8 ? fixed(double(st.bytes) / 1e9, 1) + " GB"
                                                   : fixed(double(st.bytes) / 1e6, 0) + " MB";
    if (st.ready) return "Tessellation: ready, " + gb + ". A click on the map or point values load it.";
    if (st.complete)
        return "Tessellation: built, " + gb +
               ". Its first load also writes each partition's compact copy (once; later loads take seconds).";
    if (st.built)
        return "Tessellation: " + std::to_string(st.built) + " of " + std::to_string(st.parts) + " partitions built (" +
               gb + "); Build tessellation finishes it.";
    const auto cost = server_cost(p.kw->snapshot, p.kw->phase_space, ram_bytes);
    if (cost && cost->split)
        return "Tessellation: not built (" + commas(cost->particles) + " particles: ~" +
               fixed(cost->cache_gb + (p.opts.flat_mesh ? cost->flat_gb : 0.0), 0) +
               " GB on disk, about as long as a grid run, once).";
    if (cost) return "Tessellation: made in memory when needed (" + commas(cost->particles) + " particles).";
    return "Tessellation: not built.";
}

std::string loaded_text(const QueryServer& s, bool flat_mesh) {
    const uint32_t n = s.n_partitions, held = s.resident;
    std::string parts;
    if (n > 1)
        parts = flat_mesh && held >= n ? ", " + std::to_string(n) + " partitions, mapped from disk"
                                       : ", " + std::to_string(n) + " partitions, " + std::to_string(held) +
                                             " held in memory";
    return commas(int64_t(s.n_vertices)) + " vertices" + parts;
}

std::string build_progress(const std::string& log_tail, double elapsed, bool ready) {
    static const std::regex part(R"(\[partitions (\d+)/(\d+)\])");
    std::string k, n;
    for (std::sregex_iterator it(log_tail.begin(), log_tail.end(), part), end; it != end; ++it)
        k = (*it)[1].str(), n = (*it)[2].str();
    const std::string verb = ready ? "loading" : "building";
    const std::string secs = std::to_string(int64_t(elapsed));
    if (!k.empty()) return "Tessellation: " + verb + " partition " + k + " of " + n + " (" + secs + " s)";
    if (log_tail.find("AUTO-TUNE (serve)") != std::string::npos)
        return "Tessellation: too big to hold whole: building it as partitions… " + secs + " s";
    return "Tessellation: " + verb + "… " + secs + " s";
}

std::string failure_reason(const std::string& raw) {
    static const std::regex ansi("\x1b\\[[0-9;]*[A-Za-z]");
    const std::string text = strip(std::regex_replace(raw, ansi, ""));
    if (text.empty()) return "the point evaluator stopped without a message";
    const std::string first = strip(lines_of(text)[0]);
    // the program's own '~~~ ERROR ~~~' text (up to its 'The program ended unsuccessfully!')
    if (const size_t e = text.find("~~~ ERROR ~~~"); e != std::string::npos) {
        size_t a = e + 13;
        while (a < text.size() && std::isspace(static_cast<unsigned char>(text[a]))) a++;
        if (a < text.size()) {
            static const std::regex tail(R"(\s*The program ended uns?uc+es+fully!)");
            std::smatch m;
            const std::string rest = text.substr(a);
            size_t stop = rest.size();
            const std::string after = rest.substr(1);
            if (std::regex_search(after, m, tail)) stop = 1 + size_t(m.position(0));
            std::istringstream words(rest.substr(0, stop));
            std::string w, why;
            while (words >> w) why += (why.empty() ? "" : " ") + w;
            bool cut = false;
            const std::string head = first_chars(why, 400, &cut);
            return head + (cut ? "…" : "");
        }
    }
    static const std::regex code(R"(\(exit code (-?\d+)\))");
    std::smatch m;
    if (std::regex_search(first, m, code)) {
        const int c = std::atoi(m[1].str().c_str());
        if (c < 0) {
            const std::string name = signal_name(-c);
            return "the point evaluator was killed (" + name + ")" +
                   (name == "SIGKILL" ? ": most likely the machine ran out of memory" : "");
        }
    }
    const size_t t = text.find("last log lines:");
    std::string last;
    if (t != std::string::npos)
        for (const auto& ln : lines_of(text.substr(t + 15))) {
            const std::string s = strip(ln);
            if (!s.empty() && s[0] != '[') last = s;
        }
    if (!last.empty()) {
        std::string f = first;
        while (!f.empty() && f.back() == '.') f.pop_back();
        return f + ": " + first_chars(last, 300);
    }
    return first;
}

bool mass_velocity(const PointFields& f, size_t i, int dim, double* out) {
    if (!f.per_stream || f.offsets.size() < i + 2) return false;
    const uint64_t s0 = f.offsets[i], s1 = f.offsets[i + 1];
    if (s1 <= s0 || f.stream_density.size() < s1 || f.stream_velocity.size() < s1 * uint64_t(dim)) return false;
    double W = 0;
    double m[3] = {0, 0, 0};
    for (uint64_t s = s0; s < s1; s++) {
        const double r = f.stream_density[size_t(s)];
        W += r;
        for (int c = 0; c < dim; c++) m[c] += r * f.stream_velocity[size_t(s * uint64_t(dim) + uint64_t(c))];
    }
    if (!(W > 0)) return false;
    for (int c = 0; c < dim; c++) out[c] = m[c] / W;
    return true;
}

ClickAnswer click_answer(const std::vector<double>& x, const PointFields& f) {
    ClickAnswer a;
    if (f.n == 0) return a;
    const int dim = int(x.size());
    const int n = f.streams.empty() ? 0 : f.streams[0];
    const std::string caustic = f.has_caustic && !f.caustic.empty() && (f.caustic[0] & 3) == 3 ? " · on a fold caustic" : "";
    double tr = 0;
    for (int i = 0; i < dim; i++) tr += f.dispersion[size_t(i * dim - i * (i - 1) / 2)];   // grids.sym_diag
    const double sigma = std::sqrt(std::max(tr, 0.0));
    // choice 45: the streams' mass-weighted mean velocity (the one the dispersion is about), not the plain stream mean
    std::vector<double> vm(size_t(dim), 0.0);
    const bool mass = n > 1 && mass_velocity(f, 0, dim, vm.data());
    if (!mass)
        for (int i = 0; i < dim; i++) vm[size_t(i)] = f.velocity[size_t(i)];
    double v2 = 0;
    for (int i = 0; i < dim; i++) v2 += vm[size_t(i)] * vm[size_t(i)];
    a.title = "<b>" + vec_text(x.data(), dim, 2) + " Mpc</b>: " + std::to_string(n) + " stream" + (n != 1 ? "s" : "") +
              " · ρ/ρ̄ = " + fmt_g(f.density[0], 4) + " · |v̄| = " + fixed(std::sqrt(v2), 1) + " km/s" +
              (mass ? " (mass-weighted)" : "") + " · σ = " + fixed(sigma, 1) + " km/s" + caustic;
    if (!f.per_stream || f.offsets.size() < 2) return a;
    const uint64_t s0 = f.offsets[0], s1 = f.offsets[1];
    for (uint64_t i = s0; i < s1; i++) {
        const double* v = &f.stream_velocity[size_t(i * uint64_t(dim))];
        double w = 0;
        for (int c = 0; c < dim; c++) w += v[c] * v[c];
        std::array<std::string, 6> row;
        row[0] = std::to_string(i - s0 + 1);
        row[1] = fmt_g(f.stream_density[size_t(i)], 4);
        row[2] = vec_text(v, dim, 0);
        row[3] = fixed(std::sqrt(w), 0);
        row[4] = f.has_lagrangian ? vec_text(&f.stream_lagrangian[size_t(i * uint64_t(dim))], dim, 2) : "—";
        row[5] = f.has_scalar && f.n_scalar ? fmt_g(f.stream_scalar[size_t(i * f.n_scalar)], 4) : "—";
        a.rows.push_back(row);
    }
    return a;
}

PointZoomPlan point_zoom_plan(const OutputSet& o, const ZoomRegion& z, int sub) {
    PointZoomPlan p;
    p.dim = o.dim;
    p.sub = std::max(1, sub);
    if (!o.box) {
        p.note = "this output's box is unknown, so the region cannot be placed";
        return p;
    }
    const bool flat = o.dim == 2;
    p.axis = flat ? 2 : z.axis;
    p.rest = flat ? std::array<int, 2>{0, 1} : z.rest;
    const auto cells = zoom_cells(z);
    p.n0 = cells[0], p.n1 = cells[1];
    const std::array<double, 2> lo{std::min(z.a0[0], z.a0[1]), std::min(z.a1[0], z.a1[1])},
        hi{std::max(z.a0[0], z.a0[1]), std::max(z.a1[0], z.a1[1])};
    const double dx = std::max(hi[0] - lo[0], hi[1] - lo[1]) / double(std::max(1, z.res));
    if (!(dx > 0)) {
        p.note = "the dragged region has no extent";
        return p;
    }
    // square pixels (31) about the dragged centre; the dragged region itself where it is whole pixels already
    auto side = [&](int t, int64_t n) {
        const double ext = hi[size_t(t)] - lo[size_t(t)], w = double(n) * dx;
        if (std::fabs(w - ext) <= 1e-9 * ext) return std::array<double, 2>{lo[size_t(t)], hi[size_t(t)]};
        const double c = 0.5 * (lo[size_t(t)] + hi[size_t(t)]);
        return std::array<double, 2>{c - 0.5 * w, c + 0.5 * w};
    };
    p.e0 = side(0, p.n0), p.e1 = side(1, p.n1);
    if (!flat) {
        const auto lo3 = o.lo(), len = o.length();
        p.k = std::max<int64_t>(1, std::min<int64_t>(z.thickness, o.n));
        p.i0 = slab_start(o, z);
        // the cap: one point per pixel first, then the slab's middle cell only
        if (p.points() > uint64_t(kPointZoomMax) && p.sub > 1) {
            p.sub = 1;
            p.thinned = "one point per pixel (2 × 2 would be " + commas(int64_t(4 * p.points())) + " points)";
        }
        if (p.points() > uint64_t(kPointZoomMax) && p.k > 1) {
            p.thinned += std::string(p.thinned.empty() ? "" : "; ") + "the slice's own cell only (" +
                         std::to_string(p.k) + " cells thick would be " + commas(int64_t(p.points())) + " points)";
            p.k = 1;
            p.i0 = std::min(std::max<int64_t>(0, z.index), o.n - 1);
        }
        for (int64_t i = p.i0; i < p.i0 + p.k; i++)
            p.along.push_back(lo3[size_t(p.axis)] + (double(i) + 0.5) * len[size_t(p.axis)] / double(o.n));
    } else if (p.points() > uint64_t(kPointZoomMax) && p.sub > 1) {
        p.thinned = "one point per pixel (2 × 2 would be " + commas(int64_t(4 * p.points())) + " points)";
        p.sub = 1;
    }
    return p;
}

ZoomFields point_zoom_eval(const PointZoomPlan& p, QueryServer& s,
                           const std::function<bool(uint64_t, uint64_t)>& progress) {
    if (!p.note.empty()) throw std::runtime_error(p.note);
    if (s.dim != p.dim) throw std::runtime_error("the loaded tessellation is " + std::to_string(s.dim) + "D, the output " +
                                                 std::to_string(p.dim) + "D");
    const int d = p.dim, sub = p.sub;
    const int64_t n0 = p.n0, n1 = p.n1, k = p.dim == 2 ? 1 : p.k;
    const int nd = d * (d + 1) / 2;
    ZoomFields f;
    f.dim = d;
    if (d == 2) {
        f.shape = {n0, n1};
    } else {
        f.shape.assign(3, 1);
        f.shape[size_t(p.rest[0])] = n0, f.shape[size_t(p.rest[1])] = n1, f.shape[size_t(p.axis)] = k;
    }
    const size_t cells = size_t(n0 * n1 * k);
    // the sub-points along each plane axis: pixel i's j-th at lo + (i*sub + j + 0.5) / (n*sub) * (hi - lo)
    auto coords = [](const std::array<double, 2>& e, int64_t n) {
        std::vector<double> c(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; i++) c[size_t(i)] = e[0] + (double(i) + 0.5) / double(n) * (e[1] - e[0]);
        return c;
    };
    const std::vector<double> P0 = coords(p.e0, n0 * sub), P1 = coords(p.e1, n1 * sub);
    auto flat_index = [&](int64_t r, int64_t c, int64_t t) -> size_t {
        if (d == 2) return size_t(r * n1 + c);
        int64_t x[3] = {0, 0, 0};
        x[p.rest[0]] = r, x[p.rest[1]] = c, x[p.axis] = t;
        return size_t((x[0] * f.shape[1] + x[1]) * f.shape[2] + x[2]);
    };
    std::vector<double>& den = f.data["density"];
    std::vector<double>& str = f.data["streams"];
    std::vector<double>& vel = f.data["velocity"];
    std::vector<double>& dis = f.data["dispersion_tensor"];
    den.assign(cells, 0), str.assign(cells, 0), vel.assign(cells * size_t(d), 0), dis.assign(cells * size_t(nd), 0);
    f.ncomp["density"] = 1, f.ncomp["streams"] = 1, f.ncomp["velocity"] = d, f.ncomp["dispersion_tensor"] = nd;
    std::vector<double>* grad = nullptr;
    std::vector<double>* cls = nullptr;
    std::vector<double>* sca = nullptr;
    const double w = 1.0 / double(sub * sub);
    const int64_t per_row = n1 * sub * sub * k;     // points per pixel row
    const int64_t rows = std::max<int64_t>(1, (int64_t(1) << 20) / std::max<int64_t>(1, per_row));
    const uint64_t total = p.points();
    uint64_t done = 0;
    std::vector<double> pts;
    for (int64_t r0 = 0; r0 < n0; r0 += rows) {
        const int64_t r1 = std::min(n0, r0 + rows);
        pts.clear();
        pts.reserve(size_t((r1 - r0) * per_row * d));
        // point order: pixel row, column, slab cell, then the sub-rows and sub-columns
        for (int64_t r = r0; r < r1; r++)
            for (int64_t c = 0; c < n1; c++)
                for (int64_t t = 0; t < k; t++)
                    for (int a = 0; a < sub; a++)
                        for (int b = 0; b < sub; b++) {
                            double x[3] = {0, 0, 0};
                            if (d == 2) {
                                x[0] = P0[size_t(r * sub + a)], x[1] = P1[size_t(c * sub + b)];
                            } else {
                                x[p.rest[0]] = P0[size_t(r * sub + a)];
                                x[p.rest[1]] = P1[size_t(c * sub + b)];
                                x[p.axis] = p.along[size_t(t)];
                            }
                            pts.insert(pts.end(), x, x + d);
                        }
        const PointFields q = s.evaluate(pts);
        if (q.has_velocity_gradient && !grad) {
            grad = &f.data["gradient"];
            grad->assign(cells * size_t(d * d), 0);
            f.ncomp["gradient"] = d * d;
        }
        if (q.has_caustic && !cls) {
            cls = &f.data["caustic_class"];
            cls->assign(cells, 0);
            f.ncomp["caustic_class"] = 1;
        }
        if (q.has_scalar && q.n_scalar && !sca) {
            sca = &f.data["scalar"];
            sca->assign(cells, 0);
            f.ncomp["scalar"] = 1;
        }
        size_t i = 0;                               // the point
        std::vector<double> V(size_t(sub * sub) * 3);   // a pixel's points' mass-weighted velocities
        for (int64_t r = r0; r < r1; r++)
            for (int64_t c = 0; c < n1; c++)
                for (int64_t t = 0; t < k; t++) {
                    const size_t at = flat_index(r, c, t);
                    int32_t klass = 0;
                    // choice 45: the velocity mass-weighted, the dispersion about that mean (two passes over the pixel)
                    const size_t first = i;
                    double M = 0;
                    std::array<double, 3> P{0, 0, 0};
                    for (int s2 = 0; s2 < sub * sub; s2++) {
                        const size_t pi = first + size_t(s2);
                        double* v = &V[size_t(s2) * 3];
                        if (!mass_velocity(q, pi, d, v))
                            for (int j = 0; j < d; j++) v[j] = q.velocity[pi * size_t(d) + size_t(j)];
                        const double rho = std::max(q.density[pi], 0.0);
                        M += rho;
                        for (int j = 0; j < d; j++) P[size_t(j)] += rho * v[j];
                    }
                    if (sub == 1 || !(M > 0)) {     // one point (its own values), or no mass: the plain means
                        for (int s2 = 0; s2 < sub * sub; s2++) {
                            const size_t pi = first + size_t(s2);
                            for (int j = 0; j < d; j++) vel[at * size_t(d) + size_t(j)] += w * V[size_t(s2) * 3 + size_t(j)];
                            for (int j = 0; j < nd; j++)
                                dis[at * size_t(nd) + size_t(j)] += w * q.dispersion[pi * size_t(nd) + size_t(j)];
                        }
                    } else {
                        double mean[3] = {0, 0, 0};
                        for (int j = 0; j < d; j++) mean[j] = P[size_t(j)] / M;
                        for (int j = 0; j < d; j++) vel[at * size_t(d) + size_t(j)] = mean[j];
                        for (int s2 = 0; s2 < sub * sub; s2++) {
                            const size_t pi = first + size_t(s2);
                            const double rho = std::max(q.density[pi], 0.0) / M;
                            const double* v = &V[size_t(s2) * 3];
                            int cc = 0;                 // packed upper triangle, as the server writes it
                            for (int a2 = 0; a2 < d; a2++)
                                for (int b2 = a2; b2 < d; b2++, cc++)
                                    dis[at * size_t(nd) + size_t(cc)] +=
                                        rho * (q.dispersion[pi * size_t(nd) + size_t(cc)] +
                                               (v[a2] - mean[a2]) * (v[b2] - mean[b2]));
                        }
                    }
                    for (int s2 = 0; s2 < sub * sub; s2++, i++) {
                        den[at] += w * q.density[i];
                        str[at] += w * double(q.streams[i]);
                        if (grad)                   // the server's [dd*D+j] = dv_j/dx_dd; the grid's [j*D+dd]
                            for (int dd = 0; dd < d; dd++)
                                for (int j = 0; j < d; j++)
                                    (*grad)[at * size_t(d * d) + size_t(j * d + dd)] +=
                                        w * q.velocity_gradient[i * size_t(d * d) + size_t(dd * d + j)];
                        if (cls) klass |= q.caustic[i];
                        if (sca) (*sca)[at] += w * q.scalar[i * q.n_scalar];
                    }
                    if (cls) (*cls)[at] = double(klass);
                }
        done += uint64_t((r1 - r0) * per_row);
        if (progress && !progress(done, total)) throw std::runtime_error("cancelled");
    }
    return f;
}

}  // namespace lamina::explore
