// The Explore tab's tessellation server, Qt-free (explore_server.h).
#include "explore_server.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <sstream>
#include <stdexcept>

#include "../base/ascii.h"
#include "../runs/runlog.h"
#include "../base/util.h"
#include "../../gb_units.h"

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
    p.cache_dir = !typed.empty() ? runlog::expand_user(typed)
                  : p.kw         ? kept_cache_dir(tess_run(*p.kw), run.dir, in.folders, in.ic_roots)
                                 : default_cache_dir(run.dir, in.folders);
    if (!p.kw) return p;
    p.problem = ics_problem(p.kw);
    const ServerSettings& kw = *p.kw;
    const bool ps = kw.phase_space;
    QueryServerOptions& q = p.opts;
    q.binary = (fs::path(in.repo) / binary_name(ps ? "ps" : "dtfe", "single", kw.dim)).generic_string();
    q.snapshot = kw.snapshot;
    q.phase_space = ps;
    q.dim = kw.dim;
    q.periodic = kw.periodic;
    q.input_type = kw.input_type;
    if (kw.mpc_unit) q.mpc_unit = py_float_repr(*kw.mpc_unit);
    q.lagrangian_input = kw.lagrangian_input;
    q.options = kw.options;
    // the streams with their Lagrangian positions and the fold flags (PS-DTFE), the velocity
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
    return p;
}

TessState tess_state(const ServerPlan& p) {
    if (!p.kw) return {};
    return tessellation_state(p.cache_dir, tess_run(*p.kw));
}

bool tess_quick(const ServerPlan& p, double ram_bytes) { return p.ok() && tess_quick(p, tess_state(p), ram_bytes); }
bool tess_quick(const ServerPlan& p, const TessState& now, double ram_bytes) {
    if (!p.ok()) return false;
    if (now.ready) return true;
    const auto cost = server_cost(p.kw->snapshot, p.kw->phase_space, ram_bytes);
    return cost && !cost->split;
}

namespace {
// its split partitions are made as compact copies alone (tess_cache.h)
bool compact(const ServerPlan& p) { return p.kw && compact_alone(p.kw->phase_space, p.kw->periodic, p.kw->dim); }
}  // namespace

times::Timing build_work(const ServerPlan& p) {
    times::Timing t;
    t.kind = "tessellation", t.engine = "query server, CPU";
    if (!p.kw) return t;
    t.like = p.kw->phase_space ? "ps" : "dtfe";
    t.what = fs::path(p.kw->snapshot).parent_path().parent_path().filename().generic_string();
    if (const auto cost = server_cost(p.kw->snapshot, p.kw->phase_space)) {
        t.particles = double(cost->particles);
        if (cost->split && p.opts.flat_mesh && compact(p)) t.engine = "flat Delaunay, compact copies, CPU";
    }
    return t;
}

void record_build(const ServerPlan& p, const TessState& before, double seconds, double peak_gb) {
    if (before.ready || before.complete || before.built) return;
    auto t = build_work(p);
    t.seconds = seconds, t.peak_gb = peak_gb;
    times::record(t);
}

double cache_need_gb(const ServerPlan& p, const ServerCost& cost) {
    return cost.disk_bytes(p.opts.flat_mesh, compact(p)) / gb::kDisk;
}

std::string tessellation_text(const ServerPlan& p, double ram_bytes) { return tessellation_text(p, p.ok() ? tess_state(p) : TessState{}, ram_bytes); }
std::string tessellation_text(const ServerPlan& p, const TessState& st, double ram_bytes) {
    if (!p.kw) return kNoSnapshotText;
    if (!p.problem.empty()) return p.problem;
    const std::string size = gb::disk(double(st.bytes));
    if (st.ready) return "Ready, " + size;
    if (st.complete) return "Built, " + size + "; the first load takes longer";
    if (st.built) return std::to_string(st.built) + " of " + std::to_string(st.parts) + " partitions built (" + size + ")";
    const auto cost = server_cost(p.kw->snapshot, p.kw->phase_space, ram_bytes);
    if (cost && cost->split) {
        const auto t = times::expect(build_work(p));
        return "Not built: " + gb::disk(cache_need_gb(p, *cost) * gb::kDisk) + " on disk" + (t ? ", " + times::about(*t) : "");
    }
    return cost ? "Made in memory when needed" : "Not built";
}

std::string loaded_text(const QueryServer& s) { return commas(int64_t(s.n_vertices)) + " vertices"; }

std::string build_progress(const std::string& log_tail, double elapsed, bool ready) {
    static const std::regex part(R"(\[partitions (\d+)/(\d+)\])");
    std::string k, n;
    for (std::sregex_iterator it(log_tail.begin(), log_tail.end(), part), end; it != end; ++it)
        k = (*it)[1].str(), n = (*it)[2].str();
    return std::string(ready ? "Loading" : "Building") + (k.empty() ? "…" : " partition " + k + " of " + n) + " (" +
           times::duration(elapsed) + ")";
}

std::string failure_reason(const std::string& raw) {
    static const std::regex ansi("\x1b\\[[0-9;]*[A-Za-z]");
    const std::string text = strip(std::regex_replace(raw, ansi, ""));
    if (text.empty()) return "stopped without a message";
    std::string first = strip(lines_of(text)[0]);
    // the program's own '~~~ ERROR ~~~' text (up to its 'The program ended unsuccessfully!')
    if (const size_t e = text.find("~~~ ERROR ~~~"); e != std::string::npos) {
        size_t a = e + 13;
        while (a < text.size() && ascii::space(text[a])) a++;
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
    static const std::regex code(R"(\(exit code (-?\d+)\))"), ended(R"(^DTFE server (failed while|closed its|is not accepting))");
    std::smatch m;
    if (std::regex_search(first, m, code)) {
        const int c = std::atoi(m[1].str().c_str());
        if (c < 0) {
            const std::string name = signal_name(-c);
            return name == "SIGKILL" ? kKilled : "stopped by " + name;
        }
        if (std::regex_search(first, ended)) first = "stopped (exit code " + m[1].str() + ")";
    }
    const size_t t = text.find("last log lines:");
    std::string last;
    if (t != std::string::npos)
        for (const auto& ln : lines_of(text.substr(t + 15))) {
            const std::string s = strip(ln);
            if (!s.empty() && s[0] != '[') last = s;
        }
    while (!first.empty() && first.back() == '.') first.pop_back();
    return last.empty() ? first : first + ": " + first_chars(last, 300);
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
    for (int i = 0; i < dim; i++) tr += f.dispersion[size_t(i * dim - i * (i - 1) / 2)];   // (the packed upper triangle's diagonal)
    const double sigma = std::sqrt(std::max(tr, 0.0));
    // the streams' mass-weighted mean velocity (the one the dispersion is about), not the plain stream mean
    std::vector<double> vm(size_t(dim), 0.0);
    const bool mass = n > 1 && mass_velocity(f, 0, dim, vm.data());
    if (!mass)
        for (int i = 0; i < dim; i++) vm[size_t(i)] = f.velocity[size_t(i)];
    double v2 = 0;
    for (int i = 0; i < dim; i++) v2 += vm[size_t(i)] * vm[size_t(i)];
    a.title = "<b>" + vec_text(x.data(), dim, 2) + " Mpc</b>: " + std::to_string(n) + " stream" + (n != 1 ? "s" : "") +
              " · ρ/ρ̄ = " + fmt_g(f.density[0], 4) + " · |v̄| = " + fixed(std::sqrt(v2), 1) + " km/s" +
              (mass ? " (mass-weighted)" : "") + " · dispersion σ = " + fixed(sigma, 1) + " km/s" + caustic;
    if (!f.per_stream || f.offsets.size() < 2) return a;
    const uint64_t s0 = f.offsets[0], s1 = f.offsets[1];
    for (uint64_t i = s0; i < s1; i++) {
        const double* v = &f.stream_velocity[size_t(i * uint64_t(dim))];
        double w = 0;
        for (int c = 0; c < dim; c++) w += v[c] * v[c];
        std::array<std::string, 5> row;
        row[0] = std::to_string(i - s0 + 1);
        row[1] = fmt_g(f.stream_density[size_t(i)], 4);
        row[2] = vec_text(v, dim, 0);
        row[3] = fixed(std::sqrt(w), 0);
        row[4] = f.has_lagrangian ? vec_text(&f.stream_lagrangian[size_t(i * uint64_t(dim))], dim, 2) : "—";
        a.rows.push_back(row);
    }
    return a;
}

PointZoomPlan point_zoom_plan(const OutputSet& o, const ZoomRegion& z, int sub) {
    static const char* const kOnePointText = "one point a pixel";
    PointZoomPlan p;
    p.dim = o.dim;
    p.sub = std::max(1, sub);
    if (!o.box) {
        p.note = kNoBoxText;
        return p;
    }
    const bool flat = o.dim == 2;
    p.box = o.length()[0];
    p.axis = flat ? 2 : z.axis;
    p.rest = flat ? std::array<int, 2>{0, 1} : z.rest;
    const auto cells = zoom_cells(z);
    p.n0 = cells[0], p.n1 = cells[1];
    const std::array<double, 2> lo{std::min(z.a0[0], z.a0[1]), std::min(z.a1[0], z.a1[1])},
        hi{std::max(z.a0[0], z.a0[1]), std::max(z.a1[0], z.a1[1])};
    const double dx = std::max(hi[0] - lo[0], hi[1] - lo[1]) / double(std::max(1, z.res));
    if (!(dx > 0)) {
        p.note = kNoRegionText;
        return p;
    }
    // square pixels about the dragged centre; the dragged region itself where it is whole pixels already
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
            p.thinned = kOnePointText;
        }
        if (p.points() > uint64_t(kPointZoomMax) && p.k > 1) {
            p.thinned += (p.thinned.empty() ? "" : " · ") + ("one slice cell thick, not " + std::to_string(p.k));
            p.k = 1;
            p.i0 = std::min(std::max<int64_t>(0, z.index), o.n - 1);
        }
        for (int64_t i = p.i0; i < p.i0 + p.k; i++)          // (across the face of a periodic box: at its other end)
            p.along.push_back(lo3[size_t(p.axis)] + (double((i % o.n + o.n) % o.n) + 0.5) * len[size_t(p.axis)] / double(o.n));
    } else if (p.points() > uint64_t(kPointZoomMax) && p.sub > 1) {
        p.thinned = kOnePointText;
        p.sub = 1;
    }
    return p;
}

namespace {
// Pixels of a point zoom that go to the server together: every one of these rows in every one of these columns, whose points
// so make a grid (what the server answers fastest)
struct ZoomPart {
    std::vector<int32_t> rows, cols;
    std::vector<double> points;                      // point order: pixel, slab cell, then the sub-rows and sub-columns
    int64_t pixels() const { return int64_t(rows.size() * cols.size()); }
    std::array<int32_t, 2> pixel(int64_t i) const { return {rows[size_t(i) / cols.size()], cols[size_t(i) % cols.size()]}; }
};
}  // namespace

ZoomFields point_zoom_eval(const PointZoomPlan& p, QueryServer& s, const PointZoomCalls& calls) {
    if (!p.note.empty()) throw std::runtime_error(p.note);
    if (s.dim != p.dim) throw std::runtime_error("the loaded tessellation is " + std::to_string(s.dim) + "D, the output " +
                                                 std::to_string(p.dim) + "D");
    const int d = p.dim, sub = p.sub;
    const int64_t n0 = p.n0, n1 = p.n1, k = p.dim == 2 ? 1 : p.k;
    const int nd = d * (d + 1) / 2;
    ZoomFields f;
    f.dim = d;
    const auto shape = [&](int64_t rows, int64_t cols) {
        if (d == 2) return std::vector<int64_t>{rows, cols};
        std::vector<int64_t> n(3, 1);
        n[size_t(p.rest[0])] = rows, n[size_t(p.rest[1])] = cols, n[size_t(p.axis)] = k;
        return n;
    };
    f.shape = shape(n0, n1);
    const size_t cells = size_t(n0 * n1 * k);
    // the sub-points along each plane axis: pixel i's j-th at lo + (i*sub + j + 0.5) / (n*sub) * (hi - lo)
    auto coords = [](const std::array<double, 2>& e, int64_t n) {
        std::vector<double> c(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; i++) c[size_t(i)] = e[0] + (double(i) + 0.5) / double(n) * (e[1] - e[0]);
        return c;
    };
    const std::vector<double> P0 = coords(p.e0, n0 * sub), P1 = coords(p.e1, n1 * sub);
    const auto flat_index = [&p, d](const std::vector<int64_t>& shape, int64_t r, int64_t c, int64_t t) -> size_t {
        if (d == 2) return size_t(r * shape[1] + c);
        int64_t x[3] = {0, 0, 0};
        x[p.rest[0]] = r, x[p.rest[1]] = c, x[p.axis] = t;
        return size_t((x[0] * shape[1] + x[1]) * shape[2] + x[2]);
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
    const int64_t of_pixel = int64_t(sub) * sub * k;     // its points
    const uint64_t total = p.points();

    // a part's points
    const auto place = [&](ZoomPart& part) {
        const int64_t m = part.pixels();
        part.points.resize(size_t(m * of_pixel * d));
#pragma omp parallel for schedule(static) if (m * of_pixel >= 65536)
        for (int64_t i = 0; i < m; i++) {
            double* x = part.points.data() + i * of_pixel * d;
            const auto pixel = part.pixel(i);
            const int64_t r = pixel[0], c = pixel[1];
            for (int64_t t = 0; t < k; t++)
                for (int a = 0; a < sub; a++)
                    for (int b = 0; b < sub; b++, x += d) {
                        if (d == 2) {
                            x[0] = P0[size_t(r * sub + a)], x[1] = P1[size_t(c * sub + b)];
                        } else {
                            x[p.rest[0]] = P0[size_t(r * sub + a)];
                            x[p.rest[1]] = P1[size_t(c * sub + b)];
                            x[p.axis] = p.along[size_t(t)];
                        }
                    }
        }
    };
    // ... their answer, into the fields: each pixel from its own points alone
    const auto take = [&](const ZoomPart& part, const PointFields& q) {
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
        const int64_t m = part.pixels();
#pragma omp parallel if (m * of_pixel >= 16384)
        {
            std::vector<double> V(size_t(sub * sub) * 3);   // a pixel's points' mass-weighted velocities
#pragma omp for schedule(static)
            for (int64_t px = 0; px < m; px++) {
                size_t i = size_t(px * of_pixel);           // the point
                const auto pixel = part.pixel(px);
                for (int64_t t = 0; t < k; t++) {
                    const size_t at = flat_index(f.shape, pixel[0], pixel[1], t);
                    int32_t klass = 0;
                    // the velocity mass-weighted, the dispersion about that mean (two passes over the pixel)
                    const size_t first = i;
                    double M = 0;
                    double P[3] = {0, 0, 0};
                    for (int s2 = 0; s2 < sub * sub; s2++) {
                        const size_t pi = first + size_t(s2);
                        double* v = &V[size_t(s2) * 3];
                        if (!mass_velocity(q, pi, d, v))
                            for (int j = 0; j < d; j++) v[j] = q.velocity[pi * size_t(d) + size_t(j)];
                        const double rho = std::max(q.density[pi], 0.0);
                        M += rho;
                        for (int j = 0; j < d; j++) P[j] += rho * v[j];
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
                        for (int j = 0; j < d; j++) mean[j] = P[j] / M;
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
            }
        }
    };

    // The first pass: every step-th pixel along each side (the fewest that keep it within kCoarsePoints), spread evenly. Then
    // the rows it has none of, then its own rows' other pixels
    const auto all_but = [](int64_t n, const std::vector<int32_t>& gone) {
        std::vector<int32_t> left;
        for (int32_t i = 0; i < int32_t(n); i++)
            if (!std::binary_search(gone.begin(), gone.end(), i)) left.push_back(i);
        return left;
    };
    std::vector<int32_t> R, C;                       // the first pass's rows and columns
    // (where the partitions don't all fit in memory it would read them all from the disk once more: only of a small part of the box,
    // which needs few, and whose streams are to be known before more is asked for)
    const bool small = std::max(p.e0[1] - p.e0[0], p.e1[1] - p.e1[0]) < 0.25 * p.box;
    if (total >= 4 * kCoarsePoints && (s.resident < s.n_partitions ? small : bool(calls.coarse))) {
        int64_t step = 4;
        while (uint64_t((n0 / step + 1) * (n1 / step + 1) * of_pixel) > kCoarsePoints && step < std::max(n0, n1)) step *= 2;
        const auto spread = [step](int64_t n) {
            const int64_t m = std::max<int64_t>(1, (n + step / 2) / step);
            std::vector<int32_t> at;
            for (int64_t i = 0; i < m; i++) at.push_back(int32_t(std::min<int64_t>(n - 1, (2 * i + 1) * n / (2 * m))));
            return at;
        };
        R = spread(n0), C = spread(n1);
    }
    std::vector<ZoomPart> blocks;
    if (!R.empty()) blocks.push_back({R, C, {}});
    blocks.push_back({all_but(n0, R), all_but(n1, {}), {}});
    if (!R.empty()) blocks.push_back({R, all_but(n1, C), {}});
    // Requests: the first pass, then as many rows (of a wide slab: columns of a row) as take about kPartSeconds. While the server
    // works on one, the answer of the one before is taken and the points of the next are made
    constexpr uint64_t kLargest = uint64_t(1) << 20;
    size_t block = 0, row = 0, col = 0;
    // (partitions that do not all fit in memory: each request reads its own from the disk, so few large ones)
    uint64_t least = s.resident < s.n_partitions ? kLargest : uint64_t(1) << 16;
    uint64_t most = least;                           // points of the next request
    // (every stream at a point is a record of 32 bytes, and a cluster's core has a thousand: no request brings more of them than
    // this, going by the most crowded one so far. What a small part of the box holds is found out with a small one)
    constexpr uint64_t kRecords = uint64_t(1) << 26;
    double records = 0;                              // at a point
    if (small) most = std::min(most, kCoarsePoints);
    const auto next_part = [&] {
        ZoomPart part;
        while (block < blocks.size() && !blocks[block].pixels()) block++;
        if (block == blocks.size()) return part;
        const ZoomPart& of = blocks[block];
        const uint64_t at_once = records > 0 ? std::min(most, uint64_t(double(kRecords) / records)) : most;
        const size_t room = !R.empty() && block == 0 ? size_t(of.pixels()) : size_t(std::max<uint64_t>(1, at_once / uint64_t(of_pixel)));
        const size_t rows = std::min(std::max<size_t>(1, room / of.cols.size()), col ? 1 : of.rows.size() - row);
        const size_t cols = std::min(rows > 1 ? of.cols.size() : room, of.cols.size() - col);
        part.rows.assign(of.rows.begin() + std::ptrdiff_t(row), of.rows.begin() + std::ptrdiff_t(row + rows));
        part.cols.assign(of.cols.begin() + std::ptrdiff_t(col), of.cols.begin() + std::ptrdiff_t(col + cols));
        col += cols;
        if (col == of.cols.size()) col = 0, row += rows;
        if (row == of.rows.size()) row = 0, block++;
        place(part);
        return part;
    };
    // Points of a request that takes kPartSeconds. Where the smallest take longer, one of four times as many is tried: where that
    // serves clearly more points a second, none is smaller from then on
    double least_rate = 0;
    bool tried = false;
    const auto measured = [&](uint64_t points, double seconds) {
        const double rate = double(points) / std::max(seconds, 1e-4);
        if (tried && points > 2 * least && rate > 1.4 * least_rate && seconds > kPartSeconds) least = points, least_rate = rate, tried = false;
        else if (points <= least && points > least / 2) least_rate = rate;
        most = std::clamp(uint64_t(rate * kPartSeconds), least, kLargest);
        if (!tried && least < kLargest && seconds > 2 * kPartSeconds && points <= least) most = std::min(4 * least, kLargest), tried = true;
    };
    // (the first pass's picture as a zoom of its own)
    const auto coarse_picture = [&] {
        ZoomFields c;
        c.dim = d, c.shape = shape(int64_t(R.size()), int64_t(C.size())), c.ncomp = f.ncomp;
        for (const auto& field : f.data) {
            const size_t nc = size_t(f.ncomp.at(field.first));
            std::vector<double>& to = c.data[field.first];
            to.resize(R.size() * C.size() * size_t(k) * nc);
            for (size_t i = 0; i < R.size(); i++)
                for (size_t j = 0; j < C.size(); j++)
                    for (int64_t t = 0; t < k; t++)
                        std::copy_n(field.second.begin() + std::ptrdiff_t(flat_index(f.shape, R[i], C[j], t) * nc), nc,
                                    to.begin() + std::ptrdiff_t(flat_index(c.shape, int64_t(i), int64_t(j), t) * nc));
        }
        return c;
    };
    uint64_t done = 0;
    ZoomPart now = next_part();
    auto t0 = std::chrono::steady_clock::now();
    s.ask(now.points);
    ZoomPart next = next_part();
    for (bool first = !R.empty(); now.pixels() > 0; first = false) {
        const PointFields q = s.answer(false);
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t points = uint64_t(now.pixels() * of_pixel);
        measured(points, std::chrono::duration<double>(t1 - t0).count());
        if (first && q.offsets.size() == size_t(points) + 1) {              // (its most crowded row)
            const size_t w = size_t(points) / now.rows.size();
            for (size_t i = 0; i < now.rows.size(); i++) records = std::max(records, double(q.offsets[(i + 1) * w] - q.offsets[i * w]) / double(w));
        }
        records = std::max(records, double(q.stream_density.size()) / double(points));
        done += points;
        if (calls.between) calls.between();
        if (calls.progress && !calls.progress(done, total)) throw Cancelled();
        t0 = std::chrono::steady_clock::now();
        s.ask(next.points);
        take(now, q);
        if (first && calls.coarse) calls.coarse(coarse_picture());
        now = std::move(next);
        next = next_part();
    }
    return f;
}

}  // namespace lamina::explore
