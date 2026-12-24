// lamina box-set: many boxes of one size with different seeds, run and analysed one after the other, and their voids
// combined. One box of TNG300's size holds a few hundred large voids; ten of them hold ten times as many, and their
// scatter is the real error of a single box (cosmic variance), which no error bar measured inside one box shows.
//
// For every seed: 'lamina twin --code pm' (initial conditions, particles), PS-DTFE's curved cells for each output,
// 'lamina population' and 'lamina profiles' at each smoothing; then the large files go, as far as --keep says, and the next
// box starts. So the disk holds one box's grids at a time, however many boxes the set has. A set that was stopped goes on
// where it was; asked for more boxes, it adds them.
//
// <folder>/set.json                     the set's settings (the same for every box) and its seeds
// <folder>/box-<seed>/                  one box: the twin's folder (twin.json, ics/, output/), grids/<snapshot>/, logs/
// <folder>/box-<seed>/tables/           z0.00_s5.91_population.h5, _profiles.h5 and _voids.h5 (the catalogue)
// <folder>/combined/z0.00_s5.91.h5      all boxes together: the void size function and the stacked profiles, their mean
//                                       over the boxes and its error from the scatter between them
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/resource.h>
#endif

#include "cli.h"
#include "h5util.h"
#include "npstats.h"
#include "plan_lines.h"
#include "proc.h"
#include "run_layout.h"
#include "run_times.h"
#include "table_io.h"
#include "theory.h"
#include "tools.h"
#include "twin_pm.h"
#include "twin_presets.h"
#include "util.h"
#include "void_source.h"
#include "void_stats.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
namespace po = boost::program_options;
const RunLines say;

constexpr double kH = 0.6774;               // lamina twin's cosmology (TNG's, Planck 2015)
constexpr double kSmoothMpc = 5.91;         // 10 cells of a 512^3 grid of TNG300, the void work's usual smoothing
constexpr int kExitTimeLimit = 75;          // lamina twin stopped at a batch job's time limit, with a restart file
const std::vector<std::string> kKeep = {"tables", "snapshots", "grids", "all"};

std::vector<double> parse_list(const std::string& s, const char* what) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) {
        if (t.empty()) continue;
        size_t used = 0;
        double x = 0;
        try {
            x = std::stod(t, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used != t.size()) throw std::runtime_error(std::string(what) + ": '" + t + "' is not a number");
        v.push_back(x);
    }
    return v;
}

std::string fixed(double v, int digits) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", digits, v);
    return b;
}

constexpr double kStart = 127.;          // where a box starts (lamina twin's --zstart)

// What every box of the set shares, kept in set.json: a set is one experiment, so a later call may only add boxes.
struct Setup {
    std::string sim = "TNG300";
    double box = 0;                       // Mpc/h
    int particles = 0, pm_steps = 80, pm_factor = 0, grid = 0;
    std::vector<double> redshifts, smooth_mpc;
    bool velocity = true;

    double box_mpc() const { return box / kH; }
    json::object to_json() const {
        return json::object{{"made_by", "lamina box-set"}, {"sim", sim}, {"box_mpc_h", box}, {"box_mpc", box_mpc()},
                            {"particles", particles}, {"pm_steps", pm_steps}, {"pm_factor", pm_factor},
                            {"redshifts", json::array(redshifts.begin(), redshifts.end())}, {"grid", grid},
                            {"smooth_mpc", json::array(smooth_mpc.begin(), smooth_mpc.end())}, {"velocity", velocity}};
    }
    static Setup from(const json::object& o) {
        Setup s;
        s.sim = json::value_to<std::string>(o.at("sim"));
        s.box = o.at("box_mpc_h").to_number<double>();
        s.particles = o.at("particles").to_number<int>();
        s.pm_steps = o.at("pm_steps").to_number<int>();
        s.pm_factor = o.at("pm_factor").to_number<int>();
        s.grid = o.at("grid").to_number<int>();
        s.velocity = o.at("velocity").as_bool();
        for (const auto& z : o.at("redshifts").as_array()) s.redshifts.push_back(z.to_number<double>());
        for (const auto& v : o.at("smooth_mpc").as_array()) s.smooth_mpc.push_back(v.to_number<double>());
        return s;
    }
};

std::string tag(double z, double sigma) { return "z" + fixed(z, 2) + "_s" + fmt_g(sigma, 4); }

void write_text(const fs::path& p, const std::string& text) {
    const fs::path tmp = p.string() + ".part";
    std::ofstream f(tmp);
    f << text;
    f.close();   // (a full disk shows here)
    if (!f) {
        std::error_code ec;
        fs::remove(tmp, ec);
        throw std::runtime_error("cannot write " + p.string() + " (disk full?)");
    }
    put_in_place(tmp.string(), p.string());
}

struct Failed : std::runtime_error {
    int code;
    Failed(const std::string& what, int c) : std::runtime_error(what), code(c) {}
};

// Runs a program, its output to 'log' (added to), its steps and warnings (with --verbose all of it) to our own stderr;
// throws Failed with its exit code.
void run(const std::vector<std::string>& argv, const fs::path& log, const std::string& what) {
    std::ofstream lf(log, std::ios::app);
    if (!lf) throw std::runtime_error("cannot write " + log.string());
    for (const auto& a : argv) lf << a << ' ';
    lf << "\n";
    ChildSpec spec;
    spec.argv = argv;
    spec.pipe_stdout = true;
    spec.stderr_to_stdout = true;
    Child c(spec);
    std::string line;
    while (c.read_line(line)) {
        lf << line << std::flush;
        if (verbose_output() || line.rfind("  pm: step ", 0) == 0 || line.find("WARNING") != std::string::npos || line.find("ERROR") != std::string::npos)
            std::cerr << line << std::flush;
    }
    if (const int rc = c.wait(); rc != 0) throw Failed(what + " failed (exit " + std::to_string(rc) + "), see " + log.string(), rc);
}

int count_snapshots(const fs::path& output) {
    std::error_code ec;
    int n = 0;
    for (const auto& e : fs::directory_iterator(output, ec)) {
        const std::string f = e.path().filename().string();
        n += f.rfind("snapshot_", 0) == 0 && e.path().extension() == ".hdf5";
    }
    return n;
}

struct Programs {
    std::string lamina, ps, monofonic;
    int threads = 0, pm_factor = 0;
    double restart_minutes = -1.;      // (below 0: lamina twin's own)
};

// PS-DTFE and a combined table of many boxes need more open files than macOS allows a program by default (256)
void allow_open_files(size_t n) {
#if !defined(_WIN32)
    rlimit r;
    if (getrlimit(RLIMIT_NOFILE, &r) != 0 || r.rlim_cur >= rlim_t(n)) return;
    r.rlim_cur = std::min({rlim_t(n), r.rlim_max, rlim_t(10240)});
    setrlimit(RLIMIT_NOFILE, &r);
#else
    (void)n;
#endif
}

// One box, from its seed to its tables. Every step that is done is skipped, so a stopped set goes on with it.
class Box {
public:
    Box(const fs::path& set, long seed, const Setup& s) : seed_(seed), dir_(set / ("box-" + std::to_string(seed))), s_(s) {}

    fs::path table(size_t zi, double sigma, const char* what) const {
        return runs::box_table(dir_.generic_string(), s_.redshifts[zi], sigma, what);
    }
    bool measured(size_t zi) const { return runs::box_done(dir_.generic_string(), {s_.redshifts[zi]}, s_.smooth_mpc); }
    bool done() const { return runs::box_done(dir_.generic_string(), s_.redshifts, s_.smooth_mpc); }

    // The mesh cells per axis of the box's own run (twin.json), 0: none yet
    int mesh() const {
        const auto t = read_json_file((dir_ / "twin.json").string());
        const json::value* v = t && t->is_object() ? t->as_object().if_contains("pm_mesh") : nullptr;
        return v && v->is_number() ? v->to_number<int>() : 0;
    }

    // The folder must hold nothing, or this set's box of this seed: another simulation's files would be measured as the
    // set's own and then removed.
    void check(int mesh_of_set) const {
        std::error_code ec;
        const fs::path file = dir_ / "twin.json";
        auto refuse = [&](const std::string& why = "") {
            return std::runtime_error(dir_.string() + " holds " + (why.empty() ? "other files" : "another box (" + why + ")") + ": move it away, or choose another folder");
        };
        const auto t = read_json_file(file.string());
        const json::object* o = t ? t->if_object() : nullptr;
        if (!o) {
            if (fs::exists(file, ec)) throw refuse();
            for (const fs::path& f : files())
                for (const char* d : {"output", "grids", "ics", "tables"})
                    if (*f.lexically_relative(dir_).begin() == d) throw refuse();
            return;
        }
        auto num = [&](const char* k) {
            const json::value* v = o->if_contains(k);
            return v && v->is_number() ? v->to_number<double>() : NAN;
        };
        auto same = [](double a, double b) { return std::abs(a - b) <= (b == std::round(b) ? 0. : 1e-5 * std::max(1., std::abs(b))); };   // (6 digits there)
        auto flag = [&](const char* k) {
            const json::value* v = o->if_contains(k);
            return v && v->is_bool() && v->as_bool();
        };
        const json::value* code = o->if_contains("code");
        const std::pair<const char*, double> want[] = {{"seed", double(seed_)}, {"box_mpc_h", s_.box}, {"particles", double(s_.particles)},
                                                       {"pm_steps", double(s_.pm_steps)}};
        const char* names[] = {"seed", "box in Mpc/h", "particles", "steps"};
        if (!code || *code != "pm" || flag("inverted")) throw refuse("another code, or inverted");
        const json::value* c = o->if_contains("cosmology");       // (other dark energy: only then it says w0)
        const json::value *lpt = o->if_contains("lpt_order"), *tf = o->if_contains("transfer");
        if ((c && c->is_object() && c->as_object().contains("w0")) || !same(num("zstart"), kStart) || (lpt && num("lpt_order") != 2.) ||
            (tf && *tf != "CLASS"))
            throw refuse("other dark energy or another start");
        for (size_t i = 0; i < std::size(want); i++)
            if (const double had = num(want[i].first); !same(had, want[i].second)) throw refuse(std::string(names[i]) + " " + fmt_g(had, 9) + ", not " + fmt_g(want[i].second, 9));
        if (mesh_of_set && int(num("pm_mesh")) != mesh_of_set)
            throw refuse("a " + std::to_string(int(num("pm_mesh"))) + "^3 mesh, not " + std::to_string(mesh_of_set) + "^3");
        const json::value* z = o->if_contains("redshifts");
        bool zs = z && z->is_array() && z->as_array().size() == s_.redshifts.size();
        for (size_t i = 0; zs && i < s_.redshifts.size(); i++) zs = same(z->as_array()[i].to_number<double>(), s_.redshifts[i]);
        if (!zs) throw refuse("other output redshifts");
        for (size_t i = 0; i < s_.redshifts.size(); i++)
            for (double sg : s_.smooth_mpc)
                if (const fs::path p = table(i, sg, "population"); fs::exists(p, ec)) {
                    TableReader r(p.string());
                    const long cells = long(r.attr_i64("n_grid") * r.attr_i64("catalogue_coarsen"));
                    if (cells != s_.grid) throw refuse("tables from a " + std::to_string(cells) + "^3 grid, not " + std::to_string(s_.grid) + "^3");
                }
    }

    // the files there but for logs (all that a call that failed has left)
    std::vector<fs::path> files() const {
        std::vector<fs::path> v;
        std::error_code ec;
        for (fs::recursive_directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec))
            if (!it->is_directory(ec) && it->path().extension() != ".log") v.push_back(it->path());
        return v;
    }
    // what a start that failed left goes, but for its logs; false: the initial conditions or a snapshot are there, and all stays
    bool undo() const {
        std::error_code ec;
        if (fs::exists(ics_mark(), ec) || count_snapshots(dir_ / "output")) return false;
        for (const auto& p : files()) fs::remove(p, ec);
        return true;
    }

    double on_disk_gb() const {
        double b = 0;
        std::error_code ec;
        for (fs::recursive_directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec))
            if (it->is_regular_file(ec)) b += double(it->file_size(ec));
        return b / 1e9;
    }

    void make(const Programs& p, const std::string& keep) {
        fs::create_directories(dir_ / "logs");
        fs::create_directories(dir_ / "tables");
        if (!done()) {
            particles(p);
            for (size_t i = 0; i < s_.redshifts.size(); i++)
                if (!measured(i)) measure(p, i, keep);
        }
        clean(keep);   // (after the last table: until then a stopped set starts from the snapshots, not from the seed)
    }

    // What --keep does not name goes: the box's own snapshots, grids and initial conditions, nothing else in the folder
    void clean(const std::string& keep) const {
        const size_t level = size_t(std::find(kKeep.begin(), kKeep.end(), keep) - kKeep.begin());
        const double before = on_disk_gb();
        std::string what;
        std::vector<fs::path> open;
        auto drop_name = [&](const char* name) {
            if (what.find(name) == std::string::npos) what += (what.empty() ? "" : ", ") + std::string(name);
        };
        auto drop = [&](const fs::path& p, const char* name) {
            std::error_code ec;
            if (!fs::exists(fs::symlink_status(p, ec))) return;
            drop_name(name);
            remove(p, open);
        };
        if (level < 3) drop(dir_ / "ics" / "ics.hdf5", "initial conditions"), remove(ics_mark(), open);
        for (size_t i = 0; i < s_.redshifts.size(); i++) {
            if (level < 2) {
                std::error_code ec;
                if (fs::exists(grids(i) / "ps_output.a_den", ec) || fs::exists(grids(i) / "complete", ec)) drop_name("grids");
                remove_grids(i, open);
                drop(dir_ / "grids" / snapshot(i).stem().string().substr(9), "grids");   // (where sets of Dec 2026 had them)
            }
            if (level < 1) drop(snapshot(i), "snapshots");
        }
        std::error_code ec;
        for (const char* d : {"output", "grids"})
            if (fs::is_directory(dir_ / d, ec) && fs::is_empty(dir_ / d, ec)) fs::remove(dir_ / d, ec);
        if (!what.empty())
            say("lamina box-set: seed " + std::to_string(seed_) + ": removed its " + what + " (" + fmt_g(before - on_disk_gb(), 3) + " GB, --keep " + keep + ")");
        say_open(open);
    }

private:
    // a file or folder that goes; one that another program has open stays on Windows, and is named in 'open'
    static void remove(const fs::path& p, std::vector<fs::path>& open) {
        std::error_code ec;
        fs::remove_all(p, ec);
        if (ec) open.push_back(p);
    }
    void say_open(const std::vector<fs::path>& open) const {
        if (open.empty()) return;
        say("lamina box-set: seed " + std::to_string(seed_) + ": " + open.front().string() +
            (open.size() > 1 ? " and " + std::to_string(open.size() - 1) + " more" : std::string()) +
            " could not be removed (open in another program?): the same command with --keep removes what is left");
    }
    fs::path ics_mark() const { return dir_ / "ics" / "complete"; }
    // the grids of one output, in the layout of every run (run_layout.h), and what is written about them there
    fs::path grids(size_t i) const { return runs::snapdir(layout(), int(i)); }
    runs::Run layout() const {
        runs::Run r;
        r.folder = dir_.generic_string();
        r.box = s_.box_mpc(), r.h = kH, r.particles = s_.particles;
        r.redshifts = s_.redshifts;
        return r;
    }
    // the set's own files there ('ps_output.*'); grids of another name are not its
    void remove_grids(size_t i, std::vector<fs::path>& open) const {
        const fs::path g = grids(i);
        std::error_code ec;
        std::vector<fs::path> mine;
        for (fs::directory_iterator it(g, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string n = it->path().filename().string();
            if (n.rfind("ps_output.", 0) == 0 || n == "complete") mine.push_back(it->path());
        }
        for (const auto& f : mine) remove(f, open);
        if (fs::is_directory(g, ec) && fs::is_empty(g, ec)) fs::remove(g, ec);
    }
    fs::path snapshot(size_t i) const {
        char name[64];
        std::snprintf(name, sizeof name, "snapshot_%03d.hdf5", int(i));
        return dir_ / "output" / name;
    }

    void particles(const Programs& p) {
        const int had = count_snapshots(dir_ / "output");
        const bool stopped = fs::exists(dir_ / "pm" / "restart.hdf5");
        if (had >= int(s_.redshifts.size()) && !stopped) return;
        std::string z;
        for (double v : s_.redshifts) z += (z.empty() ? "" : ",") + fmt_g(v, 9);
        std::vector<std::string> a = {p.lamina, "twin", dir_.string(), "--sim", "custom", "--box", fmt_g(s_.box, 9), "--particles",
                                      std::to_string(s_.particles), "--seed", std::to_string(seed_), "--code", "pm",
                                      "--pm-steps", std::to_string(s_.pm_steps), "--redshifts=" + z};
        if (p.pm_factor) a.insert(a.end(), {"--pm-factor", std::to_string(p.pm_factor)});
        if (!p.monofonic.empty()) a.insert(a.end(), {"--monofonic", p.monofonic});
        if (p.restart_minutes >= 0.) a.insert(a.end(), {"--restart-minutes", fmt_g(p.restart_minutes, 9)});
        if (p.threads > 0) a.insert(a.end(), {"--threads", std::to_string(p.threads)});
        const fs::path log = dir_ / "logs" / "twin.log";
        auto twin = [&](const char* how) {
            std::vector<std::string> b = a;
            b.push_back(how);
            run(b, log, "lamina twin (seed " + std::to_string(seed_) + ")");
        };
        // the initial conditions apart, with a mark once they are whole: a file monofonIC was stopped in looks the same
        if (!stopped && !had && !fs::exists(ics_mark())) {
            twin("--ics-only");
            write_text(ics_mark(), "");
        }
        twin(stopped || had ? "--continue" : "--reuse-ics");
        if (!fs::exists(snapshot(s_.redshifts.size() - 1)))
            throw std::runtime_error("lamina twin left no " + snapshot(s_.redshifts.size() - 1).string());
    }

    void measure(const Programs& p, size_t i, const std::string& keep) {
        const fs::path g = grids(i), root = g / "ps_output", mark = g / "complete";
        const fs::path ics = dir_ / "ics" / "ics.hdf5";
        const std::string z = "z = " + fixed(s_.redshifts[i], 2);
        fs::create_directories(g);
        if (!fs::exists(mark)) {
            say("lamina box-set: seed " + std::to_string(seed_) + ", " + z + ": the density on " + std::to_string(s_.grid) + "^3 cells");
            std::vector<std::string> a = {p.ps, snapshot(i).string(), root.string(), "--periodic", "--mpc-unit", "1", "--ps-elements",
                                          "quadratic", "--ps-lattice-ids", "--grid", std::to_string(s_.grid), "--field", "density_a"};
            if (s_.velocity) a.push_back("velocity_a");
            if (fs::exists(ics)) a.insert(a.end(), {"--ps-lagrangian-input", ics.string()});
            run(a, dir_ / "logs" / "ps-dtfe.log", "PS-DTFE");
            // the output's settings, as the app writes them: the box in Mpc, the snapshot it came from, its cells
            write_text(root.string() + ".gui.json",
                       py_json_dumps(runs::grid_settings(layout(), int(i), "--ps-elements quadratic --ps-lattice-ids"), 1) + "\n");
            write_text(mark, "");
        }
        for (double sg : s_.smooth_mpc) {
            say("lamina box-set: seed " + std::to_string(seed_) + ", " + z + ": the voids at " + fmt_g(sg, 4) + " Mpc");
            const fs::path pop = table(i, sg, "population"), prof = table(i, sg, "profiles"), voids = table(i, sg, "voids");
            for (const auto& [cmd, out] : {std::pair<const char*, fs::path>{"population", pop}, {"profiles", prof}}) {
                std::vector<std::string> a = {p.lamina, cmd, root.string(), "-o", out.string(), "--smooth-mpc", fmt_g(sg, 9)};
                if (p.threads > 0) a.insert(a.end(), {"--threads", std::to_string(p.threads)});
                run(a, dir_ / "logs" / "voids.log", std::string("lamina ") + cmd);
            }
            // the catalogue itself, which goes with the grids
            const std::string cat = TableReader(pop.string()).attr_str("catalogue");
            const fs::path tmp = voids.string() + ".part";
            fs::copy_file(cat, tmp, fs::copy_options::overwrite_existing);
            put_in_place(tmp.string(), voids.string());
        }
        if (keep == "tables" || keep == "snapshots") {      // the largest files, one output at a time
            std::vector<fs::path> open;                    // (clean() tries what is left once more, and says so)
            remove_grids(i, open);
        }
    }

    long seed_;
    fs::path dir_;
    const Setup& s_;
};

// The mean over the boxes of a quantity measured in each, and the error of that mean from the scatter between them.
struct MeanErr {
    double mean = NAN, err = NAN, scatter = NAN;
};
MeanErr over_boxes(const std::vector<double>& v) {
    std::vector<double> x;
    for (double a : v)
        if (std::isfinite(a)) x.push_back(a);
    MeanErr r;
    if (x.empty()) return r;
    double s = 0;
    for (double a : x) s += a;
    r.mean = s / double(x.size());
    if (x.size() < 2) return r;
    double q = 0;
    for (double a : x) q += (a - r.mean) * (a - r.mean);
    r.scatter = std::sqrt(q / double(x.size() - 1));
    r.err = r.scatter / std::sqrt(double(x.size()));
    return r;
}

// All boxes of one redshift and smoothing in one table.
void combine(const fs::path& set, const Setup& s, const std::vector<long>& seeds, size_t zi, double sigma) {
    const size_t nb = seeds.size();
    std::vector<TableReader> pop, prof;
    for (long seed : seeds) {
        const Box b(set, seed, s);
        pop.emplace_back(b.table(zi, sigma, "population").string());
        prof.emplace_back(b.table(zi, sigma, "profiles").string());
    }
    const double box = pop[0].attr_f64("box_mpc"), vol = std::pow(box, 3.0), z = pop[0].attr_f64("redshift");
    std::string cosmo_source;
    const theory::Cosmo cosmo = theory::read_cosmology(pop[0], &cosmo_source);
    const fs::path out = set / "combined" / (tag(s.redshifts[zi], sigma) + ".h5");
    fs::create_directories(out.parent_path());
    TableWriter tw(out.string());
    tw.attr("format", "lamina-box-set-1");
    tw.attr("sim", s.sim);
    tw.attr("n_boxes", int64_t(nb));
    tw.attr("box_mpc", box);
    tw.attr("particles", int64_t(s.particles));
    tw.attr("n_grid", int64_t(s.grid));
    tw.attr("redshift", z);
    tw.attr("sigma_mpc", pop[0].attr_f64("sigma_mpc"));
    tw.attr("rv_sf_definition", pop[0].attr_str("rv_sf_definition"));
    theory::write_cosmology(tw, cosmo, cosmo_source);
    tw.i64("seeds", std::vector<int64_t>(seeds.begin(), seeds.end()));

    // counts: the voids per box, their mean and scatter beside Poisson's
    std::vector<int64_t> counted, distinct;
    std::vector<double> cd, single, e_med, p_med;
    for (size_t b = 0; b < nb; b++) {
        counted.push_back(pop[b].attr_i64("n_counted"));
        cd.push_back(double(counted.back()));
        single.push_back(prof[b].attr_f64("single_box"));
        e_med.push_back(pop[b].f64("e_pct").at(1));
        p_med.push_back(pop[b].f64("p_pct").at(1));
    }
    tw.i64("voids_per_box", counted);
    tw.f64("single_stream_per_box", single);
    const MeanErr nv = over_boxes(cd), ss = over_boxes(single), em = over_boxes(e_med), pm = over_boxes(p_med);
    tw.attr("voids_mean", nv.mean), tw.attr("voids_scatter", nv.scatter);
    tw.attr("single_stream_mean", ss.mean), tw.attr("single_stream_err", ss.err);
    tw.f64("e_median", {em.mean, em.err}), tw.f64("p_median", {pm.mean, pm.err});

    // every void of the set, with the box it is in
    for (const char* k : {"r_v", "delta_counted", "r_v_sf", "e", "p", "delta_valid"}) {
        std::vector<double> all;
        std::vector<int64_t> of;
        for (size_t b = 0; b < nb; b++) {
            const std::vector<double> v = pop[b].f64(k);
            all.insert(all.end(), v.begin(), v.end());
            of.insert(of.end(), v.size(), int64_t(b));
        }
        tw.f64(k, all);
        if (std::string(k) != "delta_counted" && std::string(k) != "delta_valid" && std::string(k) != "p") tw.i64(std::string(k) + "_box", of);
    }

    // the size functions: dn/dlnR and n(> R) of each box, their mean, its error, and the Poisson error of the same counts
    const std::vector<double> edges = pop[0].f64("edges_mpc"), radii = pop[0].f64("radii_mpc");
    tw.f64("edges_mpc", edges);
    tw.f64("radii_mpc", radii);
    auto pool = [&](const std::string& from, const std::string& to, size_t n, auto width) {
        std::vector<double> per(nb * n), mean(n), err(n), scatter(n), poisson(n);
        std::vector<int64_t> total(n, 0);
        for (size_t b = 0; b < nb; b++) {
            const std::vector<int64_t> c = pop[b].i64(from);
            if (c.size() != n) throw std::runtime_error("the boxes' tables have different radius bins");
            for (size_t j = 0; j < n; j++) {
                per[b * n + j] = double(c[j]) / (vol * width(j));
                total[j] += c[j];
            }
        }
        for (size_t j = 0; j < n; j++) {
            std::vector<double> v(nb);
            for (size_t b = 0; b < nb; b++) v[b] = per[b * n + j];
            const MeanErr m = over_boxes(v);
            mean[j] = m.mean, err[j] = m.err, scatter[j] = m.scatter;
            poisson[j] = std::sqrt(double(total[j])) / (double(nb) * vol * width(j));
        }
        tw.i64(to + "_count", total);
        tw.f64(to, mean), tw.f64(to + "_err", err), tw.f64(to + "_scatter", scatter), tw.f64(to + "_poisson", poisson);
        tw.f64(to + "_boxes", per, {hsize_t(nb), hsize_t(n)});
    };
    const auto dln = [&](size_t j) { return std::log(edges[j + 1] / edges[j]); };
    const auto one = [](size_t) { return 1.0; };
    pool("abundance_count_bin", "dn_dlnr", edges.size() - 1, dln);          // every distinct void, by its R_v
    pool("abundance_count_cum", "n_cum", radii.size(), one);
    pool("sf_count_bin", "sf_dn_dlnr", edges.size() - 1, dln);              // by the radius linear theory is about
    pool("sf_count_cum", "sf_n_cum", radii.size(), one);
    for (const char* k : {"sf_theory_r_mpc", "sf_theory_dn_dlnr", "sf_theory_dn_dlnr_binned", "sf_theory_n_cum"})
        if (pop[0].has(k)) tw.f64(k, pop[0].f64(k));

    // the stacked profiles in bins of R_v: the mean over all voids; its error from leaving out one box at a time
    const std::vector<double> bins = prof[0].f64("bins"), redges = prof[0].f64("default_edges");
    const size_t ns = bins.size(), nr = redges.size() - 1;
    tw.f64("bins", bins);
    tw.f64("profile_edges", redges);
    std::vector<int64_t> count(nr, 0);
    std::vector<double> mean_r(nr, 0.);
    std::vector<std::vector<double>> r(nb);
    for (size_t b = 0; b < nb; b++) {
        r[b] = prof[b].f64("r_mpc");
        for (double v : r[b])
            for (size_t i = 0; i < nr; i++)
                if (v >= redges[i] && v < redges[i + 1]) count[i]++, mean_r[i] += v;
    }
    for (size_t i = 0; i < nr; i++) mean_r[i] = count[i] ? mean_r[i] / double(count[i]) : NAN;
    tw.i64("profile_count", count);
    tw.f64("profile_mean_r_mpc", mean_r);
    std::vector<double> density;
    for (const char* k : {"density", "v_r", "single"}) {
        const std::string name = std::string("profile_") + k;
        // (a box without a profiled void has no velocity or single-stream profiles)
        bool any = false;
        for (size_t b = 0; b < nb; b++) any = any || (!r[b].empty() && prof[b].has(name));
        if (!any) continue;
        std::vector<double> sum(nb * nr * ns, 0.), num(nb * nr * ns, 0.), mean(nr * ns, NAN), err(nr * ns, NAN);
        for (size_t b = 0; b < nb; b++) {
            if (r[b].empty()) continue;
            if (!prof[b].has(name)) throw std::runtime_error("the profiles of seed " + std::to_string(seeds[b]) + " hold no " + k + ", those of other boxes do");
            const std::vector<double> v = prof[b].f64(name);
            if (v.size() != r[b].size() * ns) throw std::runtime_error("the boxes' profiles have different shells");
            for (size_t t = 0; t < r[b].size(); t++)
                for (size_t i = 0; i < nr; i++) {
                    if (!(r[b][t] >= redges[i] && r[b][t] < redges[i + 1])) continue;
                    for (size_t j = 0; j < ns; j++)
                        if (const double x = v[t * ns + j]; std::isfinite(x)) sum[(b * nr + i) * ns + j] += x, num[(b * nr + i) * ns + j] += 1.;
                }
        }
        for (size_t i = 0; i < nr; i++)
            for (size_t j = 0; j < ns; j++) {
                double S = 0, N = 0;
                for (size_t b = 0; b < nb; b++) S += sum[(b * nr + i) * ns + j], N += num[(b * nr + i) * ns + j];
                if (N <= 0) continue;
                mean[i * ns + j] = S / N;
                std::vector<double> left;
                size_t with = 0;   // the boxes with a void here: one alone says nothing about the scatter between them
                for (size_t b = 0; b < nb; b++) {
                    const double n = N - num[(b * nr + i) * ns + j];
                    with += num[(b * nr + i) * ns + j] > 0;
                    if (n > 0) left.push_back((S - sum[(b * nr + i) * ns + j]) / n);
                }
                if (with < 2 || left.size() < 2) continue;
                double m = 0, q = 0;
                for (double x : left) m += x / double(left.size());
                for (double x : left) q += (x - m) * (x - m);
                err[i * ns + j] = std::sqrt(q * double(left.size() - 1) / double(left.size()));
            }
        tw.f64(k, mean, {hsize_t(nr), hsize_t(ns)});
        tw.f64(std::string(k) + "_err", err, {hsize_t(nr), hsize_t(ns)});
        if (std::string(k) == "density") density = mean;
        if (std::string(k) == "v_r" && std::isfinite(z)) {   // linear theory of the stacked density
            std::vector<double> lin(nr * ns, NAN);
            for (size_t i = 0; i < nr; i++) {
                if (!count[i]) continue;
                const std::vector<double> v = linear_v_r(bins, &density[i * ns], mean_r[i], z, cosmo);
                std::copy(v.begin(), v.end(), lin.begin() + long(i * ns));
            }
            tw.f64("v_r_linear", lin, {hsize_t(nr), hsize_t(ns)});
        }
    }
    tw.close();
    say("lamina box-set: z = " + fixed(s.redshifts[zi], 2) + ", " + fmt_g(sigma, 4) + " Mpc: " + std::to_string(nb) + " box" +
        (nb > 1 ? "es" : "") + ", " + fmt_g(nv.mean * double(nb), 8) + " voids, " + fmt_g(nv.mean, 4) + " a box" +
        (nb > 1 ? " (scatter " + fmt_g(nv.scatter, 3) + ", Poisson " + fmt_g(std::sqrt(nv.mean), 3) + ")" : std::string()) +
        ", " + fmt_g(100 * ss.mean, 4) + (nb > 1 ? " +- " + fmt_g(100 * ss.err, 2) : std::string()) +
        "% of the volume with one stream -> " + out.string());
}

}  // namespace

int run_box_set(int argc, char** argv) {
    std::string folder, sim = "TNG300", redshifts = "0", smooth, seeds_arg, keep = "snapshots", monofonic, ps;
    double box = 0, min_free = 20, restart_minutes = -1;
    long first_seed = 1001;
    int boxes = 0, particles = 0, grid = 0, pm_steps = 80, pm_factor = 0, threads = 0;
    bool plan = false, only_combine = false, no_velocity = false;
    po::options_description opts(
        "lamina box-set <folder> --boxes N [--sim TNG300|TNG100|TNG50|Gpc] [--redshifts LIST] [options]\n\n"
        "Many boxes of one size, each with a seed of its own: simulated, gridded and searched for voids one after the other, "
        "and their voids combined, with errors from the scatter between the boxes. The same command goes on with a stopped "
        "set; a larger --boxes adds boxes.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("boxes", po::value(&boxes), "how many boxes the set is to have")
        ("sim", po::value(&sim), "a box's size and particles: TNG300 (default), TNG100, TNG50 or Gpc (680 Mpc/h)")
        ("box", po::value(&box), "the size of a box in Mpc/h instead")
        ("particles", po::value(&particles), "particles per axis, even (default: the size's own, 624 for TNG300)")
        ("first-seed", po::value(&first_seed), "the first box's seed (default 1001); the others count up from it")
        ("seeds", po::value(&seeds_arg), "the seeds themselves instead, comma separated")
        ("redshifts", po::value(&redshifts), "output redshifts, comma separated (default 0)")
        ("smooth-mpc", po::value(&smooth), "the voids' smoothing lengths in Mpc, comma separated (default 5.91, or a 51st of a "
                                           "smaller box)")
        ("grid", po::value(&grid), "the density grid's cells per axis (default 1024; 512 or 256 for few particles)")
        ("no-velocity", po::bool_switch(&no_velocity), "leave the velocity grid and the voids' velocity profiles out")
        ("keep", po::value(&keep), "what stays of each box: tables, snapshots (default), grids (snapshots too) or all (the "
                                   "initial conditions too); less than before removes files")
        ("min-free-gb", po::value(&min_free), "stop before a box that would leave less than this free (default 20)")
        ("pm-steps", po::value(&pm_steps), "lamina twin's --pm-steps (default 80)")
        ("pm-factor", po::value(&pm_factor), "mesh cells per particle spacing: 1 to 4 (default: by the memory)")
        ("restart-minutes", po::value(&restart_minutes), "minutes between a run's restart files; 0: none")
        ("monofonic", po::value(&monofonic), "the monofonIC program (default 'monofonIC' in PATH)")
        ("ps-dtfe", po::value(&ps), "the PS-DTFE program (default: the one beside lamina)")
        ("threads", po::value(&threads), "threads (default: all cores)")
        ("combine", po::bool_switch(&only_combine), "only combine the boxes that are done")
        ("verbose", kVerboseHelp)
        ("plan", po::bool_switch(&plan), "say what the set needs (memory, disk) and stop");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&folder));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("box-set", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    verbose_output() = verbose_output() || vm.count("verbose");
    setenv("LAMINA_VERBOSE", "3", 1);   // (its programs': the logs of the boxes hold every line)
    if (folder.empty()) return say("lamina box-set: give the set's folder ('lamina box-set --help')"), 2;
    try {
        h5::quiet();
        const fs::path root = fs::absolute(folder), file = root / "set.json";
        if (std::find(kKeep.begin(), kKeep.end(), keep) == kKeep.end())
            throw std::runtime_error("--keep takes tables, snapshots, grids or all");
        if (vm.count("restart-minutes") && !(restart_minutes >= 0.)) throw std::runtime_error("--restart-minutes takes 0 or more");
        // the set's settings: kept from its first call (a set is one experiment), or worked out from the options
        Setup s;
        std::vector<long> seeds;
        const std::string bad = "the settings of the set in this folder cannot be read: choose another folder";
        const auto old = read_json_file(file.string());
        if (const json::object* o = old ? old->if_object() : nullptr; o && o->contains("made_by") && o->at("made_by") == "lamina box-set") {
            try {
                s = Setup::from(*o);
                for (const auto& v : o->at("seeds").as_array()) seeds.push_back(v.to_number<long>());
                if (const json::value* v = o->if_contains("keep"); v && !vm.count("keep")) keep = json::value_to<std::string>(*v);
                if (!s.redshifts.empty() && s.redshifts.front() >= kStart) s = Setup(), seeds.clear();   // (no box of it could be made)
            } catch (const std::exception&) {              // (a key that is missing or of another type)
                throw std::runtime_error(bad);
            }
        } else if (fs::exists(file)) {
            throw std::runtime_error(bad);
        } else if (only_combine) {
            throw std::runtime_error("no " + file.string() + ": no set to combine");
        }
        {
            Setup w = s;
            if (!seeds.empty()) {   // options given again must be the set's own
                if (vm.count("sim") && !vm.count("box")) w.sim = sim;
            } else {
                w.sim = vm.count("box") ? "custom" : sim;
            }
            const TwinPreset* p = twin_preset(w.sim);
            if (vm.count("box")) w.sim = "custom", w.box = box;
            else if (p) w.box = p->box;
            else if (seeds.empty()) throw std::runtime_error("unknown --sim '" + sim + "' (TNG300, TNG100, TNG50 or Gpc; else --box and --particles)");
            if (vm.count("particles")) w.particles = particles;
            else if (seeds.empty()) w.particles = p ? p->particles : 0;
            if (seeds.empty() || vm.count("redshifts")) {
                w.redshifts = parse_list(redshifts, "--redshifts");
                std::sort(w.redshifts.begin(), w.redshifts.end(), std::greater<double>());
                w.redshifts.erase(std::unique(w.redshifts.begin(), w.redshifts.end()), w.redshifts.end());
            }
            if (seeds.empty() || vm.count("smooth-mpc")) {
                w.smooth_mpc = parse_list(smooth, "--smooth-mpc");
                if (w.smooth_mpc.empty()) w.smooth_mpc = {std::min(kSmoothMpc, std::round(w.box_mpc() / 51.2 * 1e4) / 1e4)};
            }
            if (vm.count("grid")) w.grid = grid;
            else if (seeds.empty()) w.grid = set_grid(w.particles);
            if (seeds.empty() || vm.count("pm-steps")) w.pm_steps = pm_steps;
            if (seeds.empty() || vm.count("pm-factor")) w.pm_factor = pm_factor;
            if (seeds.empty() || no_velocity) w.velocity = !no_velocity;
            w.box = std::stod(fmt_g(w.box, 6));   // (the digits lamina twin writes for monofonIC, and so the snapshots')
            if (!(w.box > 0)) throw std::runtime_error("--box takes a size in Mpc/h");
            if (w.particles < 8 || w.particles % 2) throw std::runtime_error("--particles must be even (and is needed with --box)");
            if (w.redshifts.empty() || !(w.redshifts.back() > -0.99)) throw std::runtime_error("--redshifts takes one or more redshifts above -0.99");
            if (w.redshifts.front() >= kStart)
                throw std::runtime_error("redshift " + fmt_g(w.redshifts.front(), 6) + " is too high: the boxes start at z = " + fmt_g(kStart, 6));
            for (double v : w.smooth_mpc)
                if (!(v > 0 && v < w.box_mpc() / 4)) throw std::runtime_error("--smooth-mpc takes lengths in Mpc, well under the box");
            std::set<std::string> tags;   // (the tables' names: the redshift to 2 decimals, the smoothing to 4 digits)
            for (double z : w.redshifts)
                for (double v : w.smooth_mpc)
                    if (!tags.insert(tag(z, v)).second)
                        throw std::runtime_error("give redshifts at least 0.01 apart and smoothing lengths that differ in 4 digits");
            if (w.grid < 32 || w.grid > 4096) throw std::runtime_error("--grid takes 32 to 4096 cells per axis");
            if (!seeds.empty()) {
                const json::object a = s.to_json(), b = w.to_json();
                std::string other;
                for (const auto& kv : a)
                    if (kv.value() != b.at(kv.key()))
                        other += (other.empty() ? "" : "; ") + std::string(kv.key()) + " " + py_json_dumps(kv.value()) + ", not " + py_json_dumps(b.at(kv.key()));
                if (!other.empty())
                    throw std::runtime_error("this set was started with other settings (" + other + "): use the same, or choose another folder");
            }
            s = w;
        }
        // the seeds: those the set has, then new ones
        bool fresh = seeds.empty();            // nothing of the set is there yet
        std::vector<long> want = seeds;
        for (double v : parse_list(seeds_arg, "--seeds"))
            if (std::find(want.begin(), want.end(), long(v)) == want.end()) want.push_back(long(v));
        if (!seeds_arg.empty() && !vm.count("boxes")) boxes = int(want.size());
        if (!only_combine && !vm.count("boxes") && seeds_arg.empty() && seeds.empty()) throw std::runtime_error("--boxes takes how many boxes the set is to have");
        for (long k = first_seed; int(want.size()) < boxes; ++k)
            if (std::find(want.begin(), want.end(), k) == want.end()) want.push_back(k);
        for (long v : want)
            if (v <= 0) throw std::runtime_error("seeds are whole numbers above 0");
        seeds = want;
        allow_open_files(2 * seeds.size() + 128);
        if (threads > 0) setenv("OMP_NUM_THREADS", std::to_string(threads).c_str(), 1);   // (PS-DTFE's)
        // the mesh: the first box's, which lamina twin chose for the memory it had
        int mesh = s.pm_factor * s.particles;
        for (long v : seeds)
            if (!mesh) mesh = Box(root, v, s).mesh();
        for (long v : seeds) Box(root, v, s).check(mesh), fresh = fresh && Box(root, v, s).files().empty();

        auto finished = [&] {
            std::vector<long> d;
            for (long v : seeds)
                if (Box(root, v, s).done()) d.push_back(v);
            return d;
        };
        auto combine_all = [&](const std::vector<long>& d) {
            for (size_t i = 0; i < s.redshifts.size(); i++)
                for (double sg : s.smooth_mpc) combine(root, s, d, i, sg);
        };
        if (only_combine) {
            const auto d = finished();
            if (d.empty()) throw std::runtime_error("no box of the set is done yet");
            combine_all(d);
            return 0;
        }

        // the disk: what every box leaves, and what the largest moment of one box adds (the initial conditions as monofonIC
        // writes them beside their smaller copy, or the snapshots with a restart file and the one it replaces, or one output's grids)
        const double n3 = std::pow(double(s.particles), 3), cells = std::pow(double(s.grid), 3), nz = double(s.redshifts.size());
        const double snap = pm_snapshot_bytes(true) * n3 / 1e9, grids = 4e-9 * cells * (s.velocity ? 5 : 2);
        const double left = keep == "tables" ? 0. : nz * snap + (keep == "snapshots" ? 0. : nz * grids) + (keep == "all" ? snap : 0.);
        const double most = std::max({28e-9 * n3 + snap, snap + nz * snap + (restart_minutes == 0. ? 0. : 48e-9 * n3),
                                      snap + nz * snap + (keep == "grids" || keep == "all" ? nz : 1.) * grids * 1.1});
        const size_t todo = seeds.size() - finished().size();
        auto g3 = [](double v) { return fmt_g(v, 3); };
        if (!plan) say(version_line());
        say("lamina box-set: " + std::to_string(seeds.size()) + (seeds.size() == 1 ? " box of " : " boxes of ") + fmt_g(s.box, 6) + " Mpc/h (" + fmt_g(s.box_mpc(), 4) + " Mpc), " +
            std::to_string(s.particles) + "^3 particles each, together the volume of one " +
            fmt_g(s.box_mpc() * std::cbrt(double(seeds.size())), 4) + " Mpc box; " + std::to_string(todo) + " to do");
        const double ram = physical_memory_bytes() / gb::kMemory;
        const int cells_pm = pm_mesh_size(mesh > 0 ? double(mesh) / s.particles : pm_mesh_factor(s.particles, ram), s.particles);
        // the largest of a box's three steps: its initial conditions, its run and its grids (ps_lattice_plan.h's least)
        const double start = monofonic_memory_gb(n3), solver = pm_memory_gb(n3, cells_pm, threads > 0 ? threads : usable_threads()), cut = (24.2 * n3 + 1e9) / gb::kMemory;
        const double needed = std::max({start, solver, cut});
        say(plan_lines::memory(needed, ram));
        say("  disk: " + (left > 0 ? g3(left * double(todo)) + " GB in all, " + g3(left) + " GB a box (" + g3(most) + " GB while one runs)"
                                  : g3(most) + " GB while a box runs, then only its tables"));
        times::Timing work;            // (one box, all of it)
        work.kind = "box", work.engine = "CPU", work.particles = n3, work.cells = cells;
        work.like = std::to_string(s.redshifts.size()) + " redshifts, " + std::to_string(s.smooth_mpc.size()) + " smoothings" + (s.velocity ? ", velocities" : "");
        if (const auto t = times::expect(work); t && todo) {
            auto all = *t;
            all.seconds *= double(todo);
            say("  time: " + (todo > 1 ? times::about(*t) + " a box, " + times::duration(all.seconds) + " in all" : times::about(all)));
        }
        const int factor = cells_pm / s.particles;
        say(plan_lines::mesh(cells_pm, factor));
        // (each box's voids, as 'lamina population' searches them here)
        OutputInput density;
        density.n = s.grid, density.frame.cell_mpc = s.box_mpc() / s.grid;
        int blocks = 1;
        for (double sg : s.smooth_mpc) blocks = std::max(blocks, catalogue_blocks(density, {}, sg));
        if (blocks > 1) say("  voids: searched on averages over " + std::to_string(blocks) + "^3 cells, for lack of memory");
        const bool too_large = ram > 0 && needed > 0.9 * ram;
        if (too_large) say(std::string("  WARNING: more than this computer's memory: lower --particles") + (needed == solver ? " or --pm-factor" : ""));
        else if (const std::string w = plan_lines::little_free(needed); !w.empty()) say(w);
        if (factor < 2 && !too_large) say(plan_lines::kCoarse);
        auto free_gb = [&] {
            const double b = disk_free_bytes(nearest_folder(root.string()));
            return b > 0. ? b / 1e9 : 1e30;
        };
        if (const double f = free_gb(); f - min_free < left * double(todo > 0 ? todo - 1 : 0) + (todo ? most : 0)) {
            const long room = std::max(0L, left > 0 ? long((f - min_free - most) / left) + (f - min_free >= most) : f - min_free >= most ? long(todo) : 0L);
            say("  WARNING: " + (room ? "room for " + std::to_string(room) + " more " + (room == 1 ? "box" : "boxes") : std::string("no room for another box")) + " (" + g3(f) +
                " GB free, " + g3(min_free) + " GB kept free)");
        }
        if (plan) return 0;
        fs::create_directories(root);
        const runs::FolderHold hold(root.string(), "lamina box-set");

        Programs p;
        p.lamina = self_exe_path();
        const std::string ps_at = fs::absolute(ps.empty() ? fs::path(p.lamina).parent_path() / "PS-DTFE" : fs::path(ps)).generic_string();
        p.ps = which(ps_at);   // (Windows: PS-DTFE.exe)
        p.monofonic = monofonic, p.threads = threads, p.restart_minutes = restart_minutes;
        if (todo && p.ps.empty()) throw std::runtime_error("no PS-DTFE program at " + ps_at + " (make PS-DTFE, or --ps-dtfe PATH)");
        json::object js = s.to_json();
        js["seeds"] = json::array(seeds.begin(), seeds.end());
        js["keep"] = keep;
        if (!old || *old != json::value(js)) write_text(file, py_json_dumps(js, 2) + "\n");
        // a first box that fails before anything of it is kept takes the settings with it: they would bind the folder
        struct Unbind {
            std::function<void()> undo;
            ~Unbind() {
                if (undo) undo();
            }
        } unbind;
        if (fresh)
            unbind.undo = [&] {
                std::error_code ec;
                if (Box(root, seeds.front(), s).undo()) fs::remove(file, ec);
            };
        size_t k = 0;
        bool combined = false;
        for (long seed : seeds) {
            Box b(root, seed, s);
            ++k;
            if (!b.done()) {
                const double needs = std::max(0., most - b.on_disk_gb());   // (a stopped box has part of it already)
                if (const double f = free_gb(); f - needs < min_free)
                    throw std::runtime_error("only " + g3(f) + " GB is free: box " + std::to_string(k) + " needs " + g3(needs) + " GB, and " + g3(min_free) +
                                             " GB is kept free; the finished boxes are combined");
                say("lamina box-set: box " + std::to_string(k) + " of " + std::to_string(seeds.size()) + " (seed " + std::to_string(seed) + ")");
                p.pm_factor = mesh / s.particles;
                const bool whole = !(b.on_disk_gb() > 0);          // (no part of it from a run that stopped)
                const auto t0 = std::chrono::steady_clock::now();
                b.make(p, keep);
                if (whole) {
                    work.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    work.peak_gb = times::own_peak_gb(true);
                    times::record(work);
                }
                unbind.undo = nullptr;
                if (!mesh) mesh = b.mesh();
                combine_all(finished());   // (after every box: the set so far can be looked at)
                combined = true;
            } else if (vm.count("keep")) {
                b.clean(keep);   // (a smaller --keep than last time, said now: the files go)
            }
        }
        if (!combined) combine_all(finished());
        say("lamina box-set: done; the combined tables are in " + (root / "combined").string() + peak_memory());
        return 0;
    } catch (const Failed& e) {
        say(std::string("lamina box-set: ") + e.what());
        if (e.code == kExitTimeLimit) say("lamina box-set: stopped at the time limit; the same command goes on with it");
        return e.code == kExitTimeLimit ? kExitTimeLimit : 1;
    } catch (const std::exception& e) {
        say(std::string("lamina box-set: ") + e.what());
        return 1;
    }
}

}  // namespace lamina
