// lamina box-set: many boxes of one size with different seeds, run and analysed one after the other, and their voids
// combined. One box of TNG300's size holds a few hundred large voids; ten of them hold ten times as many, and their
// scatter is the real error of a single box (cosmic variance), which no error bar measured inside one box shows.
//
// For every seed: 'lamina twin --code pm' (initial conditions, particles), PS-DTFE's curved cells for each output,
// 'lamina population', 'lamina profiles' and 'lamina multistream' at each smoothing; then the large files go, as far as --keep
// says, and the next box starts. So the disk holds one box's grids at a time, however many boxes the set has. A set that was
// stopped goes on where it was; asked for more boxes, it adds them.
//
// A set can have another universe than TNG's (--no-dark-energy, --w0, --wa, --omega-m, --sigma-8), and a partner (--pair):
// a set with the same boxes in another universe. The boxes of one seed start from the same field, so their difference is
// the universe's, with an error from the scatter between the pairs.
//
// <folder>/set.json                     the set's settings (the same for every box) and its seeds
// <folder>/box-<seed>/                  one box: the twin's folder (twin.json, ics/, output/), grids/<snapshot>/, logs/
// <folder>/box-<seed>/tables/           z0.00_s5.91_population.h5, _profiles.h5, _multistream.h5 and _voids.h5 (the catalogue)
// <folder>/combined/z0.00_s5.91.h5      all boxes together: the void size function and the stacked profiles, their mean
//                                       over the boxes and its error from the scatter between them
// <folder>/pairs/z0.28_with_z0.00_s5.91.h5    with a partner: what changes from its output at z = 0 to this set's at z = 0.28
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

#include "box_set_pairs.h"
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

// What every box of the set shares, kept in set.json: a set is one experiment, so a later call may only add boxes.
struct Setup {
    std::string sim = "TNG300";
    double box = 0;                       // Mpc/h
    int particles = 0, pm_steps = 80, pm_factor = 0, grid = 0;
    std::vector<double> redshifts, smooth_mpc;
    bool velocity = true;
    double streams_mpc = 0;               // 'lamina multistream --spacing': the particles whose sheet is counted (0: not counted)
    SetModel model;                       // its universe

    double box_mpc() const { return box / kH; }
    json::object to_json() const {
        json::object o{{"made_by", "lamina box-set"}, {"sim", sim}, {"box_mpc_h", box}, {"box_mpc", box_mpc()},
                       {"particles", particles}, {"pm_steps", pm_steps}, {"pm_factor", pm_factor},
                       {"redshifts", json::array(redshifts.begin(), redshifts.end())}, {"grid", grid},
                       {"smooth_mpc", json::array(smooth_mpc.begin(), smooth_mpc.end())}, {"velocity", velocity}};
        if (streams_mpc > 0) o["multistream_mpc"] = streams_mpc;
        if (json::object c = model.to_json(); !c.empty()) o["cosmology"] = std::move(c);
        return o;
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
        if (const json::value* v = o.if_contains("multistream_mpc")) s.streams_mpc = v->to_number<double>();
        if (const json::value* c = o.if_contains("cosmology"); c && c->is_object()) s.model = SetModel::from(&c->as_object());
        return s;
    }
    // where two sets differ, but for 'without': "grid 512, not 1024"
    static std::string other(const json::object& a, const json::object& b, const std::set<std::string>& without = {}) {
        std::string out;
        auto word = [](const json::object& o, const std::string& k) {
            const json::value* v = o.if_contains(k);
            return v ? py_json_dumps(*v) : std::string(k == "multistream_mpc" ? "0" : "the usual");
        };
        std::set<std::string> keys;
        std::vector<std::string> order;
        for (const json::object* o : {&a, &b})
            for (const auto& kv : *o)
                if (const std::string k(kv.key()); !without.count(k) && keys.insert(k).second) order.push_back(k);
        for (const std::string& k : order)
            if (word(a, k) != word(b, k)) out += (out.empty() ? "" : "; ") + k + " " + word(a, k) + ", not " + word(b, k);
        return out;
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
    bool measured(size_t zi) const { return runs::box_done(dir_.generic_string(), {s_.redshifts[zi]}, s_.smooth_mpc, s_.streams_mpc > 0); }
    bool done() const { return runs::box_done(dir_.generic_string(), s_.redshifts, s_.smooth_mpc, s_.streams_mpc > 0); }
    // its voids are measured (a box from before its set counted streams has no multistream tables yet)
    bool has_voids() const { return runs::box_done(dir_.generic_string(), s_.redshifts, s_.smooth_mpc, false); }
    PairedTables tables(size_t zi, double sigma) const {
        std::error_code ec;
        const fs::path streams = table(zi, sigma, "multistream");
        return {table(zi, sigma, "population").string(), table(zi, sigma, "profiles").string(), table(zi, sigma, "voids").string(), fs::exists(streams, ec) ? streams.string() : ""};
    }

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
        const json::value* c = o->if_contains("cosmology");
        const json::value *lpt = o->if_contains("lpt_order"), *tf = o->if_contains("transfer");
        if (const SetModel had = SetModel::from(c ? c->if_object() : nullptr); !(had == s_.model))
            throw refuse("another universe: " + had.words(s_.model) + ", not " + s_.model.words(had));
        if (!same(num("zstart"), s_.model.start()) || (lpt && num("lpt_order") != 2.) || (tf && *tf != "CLASS")) throw refuse("another start");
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

    // 'lamina twin' as it makes this box
    std::vector<std::string> twin(const Programs& p) const {
        std::string z;
        for (double v : s_.redshifts) z += (z.empty() ? "" : ",") + fmt_g(v, 9);
        std::vector<std::string> a = {p.lamina, "twin", dir_.string(), "--sim", "custom", "--box", fmt_g(s_.box, 9), "--particles",
                                      std::to_string(s_.particles), "--seed", std::to_string(seed_), "--code", "pm",
                                      "--pm-steps", std::to_string(s_.pm_steps), "--redshifts=" + z};
        for (const std::string& o : s_.model.twin_options()) a.push_back(o);
        if (p.pm_factor) a.insert(a.end(), {"--pm-factor", std::to_string(p.pm_factor)});
        if (!p.monofonic.empty()) a.insert(a.end(), {"--monofonic", p.monofonic});
        if (p.restart_minutes >= 0.) a.insert(a.end(), {"--restart-minutes", fmt_g(p.restart_minutes, 9)});
        if (p.threads > 0) a.insert(a.end(), {"--threads", std::to_string(p.threads)});
        return a;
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
        const bool ran = had >= int(s_.redshifts.size()) && !stopped;
        if (ran && (!(s_.streams_mpc > 0) || (fs::exists(dir_ / "ics" / "ics.hdf5") && fs::exists(ics_mark())))) return;
        auto go = [&](const char* how) {
            std::vector<std::string> a = twin(p);
            a.push_back(how);
            run(a, dir_ / "logs" / "twin.log", "lamina twin (seed " + std::to_string(seed_) + ")");
        };
        // the initial conditions apart, with a mark once they are whole: a file monofonIC was stopped in looks the same
        auto start = [&] {
            fs::remove(ics_mark());
            go("--ics-only");
            write_text(ics_mark(), "");
        };
        if (ran) return start();               // (the streams are counted from it: a box that kept its snapshots only)
        if (!stopped && !had && !fs::exists(ics_mark())) start();
        go(stopped || had ? "--continue" : "--reuse-ics");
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
            // (the catalogue is written with the first table, beside the grids: without a copy of it here that table is made again)
            std::error_code ec;
            if (fs::exists(pop, ec) && !fs::exists(voids, ec) && !fs::exists(TableReader(pop.string()).attr_str("catalogue"), ec)) fs::remove(pop);
            for (const auto& [cmd, out] : {std::pair<const char*, fs::path>{"population", pop}, {"profiles", prof}, {"multistream", table(i, sg, "multistream")}}) {
                const bool streams = out.stem().string().ends_with("multistream");
                if (fs::exists(out, ec) || (streams && !(s_.streams_mpc > 0))) continue;
                std::vector<std::string> a = {p.lamina, cmd, root.string(), "-o", out.string(), "--smooth-mpc", fmt_g(sg, 9)};
                if (streams) a.insert(a.end(), {"--spacing", fmt_g(s_.streams_mpc, 9), "--voids", "--snapshot", snapshot(i).string(), "--ics", ics.string()});
                if (p.threads > 0) a.insert(a.end(), {"--threads", std::to_string(p.threads)});
                run(a, dir_ / "logs" / "voids.log", std::string("lamina ") + cmd);
            }
            if (fs::exists(voids, ec)) continue;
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
    std::vector<double> multi;             // three streams or more, counted at points (NaN: a box from before the set counted them)
    double spacing = 0;                    // (of the particles used: a whole number of them along the box)
    for (long seed : seeds) {
        multi.push_back(NAN);
        const std::string t = Box(set, seed, s).tables(zi, sigma).streams;
        if (t.empty()) continue;
        const TableReader r(t);
        multi.back() = r.f64("volume_fraction").at(0), spacing = r.attr_f64("spacing_mpc");
    }
    if (const MeanErr m = over_boxes(multi); std::isfinite(m.mean)) {
        tw.f64("multi_stream_per_box", multi);
        tw.attr("multi_stream_mean", m.mean), tw.attr("multi_stream_err", m.err), tw.attr("multi_stream_spacing_mpc", spacing);
    }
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
                if (with >= 2) err[i * ns + j] = left_out_error(left);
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

// The set that this one is paired with: its boxes in another universe, wherever that set is
struct Partner {
    fs::path folder;
    Setup s;
    std::vector<long> seeds;               // those with every table first
    size_t done = 0;

    // throws where no set is there (its disk is not connected, or it moved) or its settings cannot be read
    static Partner at(const fs::path& folder) {
        if (std::error_code ec; !fs::exists(folder / "set.json", ec)) throw std::runtime_error("no box set in " + folder.string());
        const auto v = read_json_file((folder / "set.json").string());
        const json::object* o = v ? v->if_object() : nullptr;
        Partner p;
        p.folder = folder;
        try {
            if (!o || o->at("made_by") != "lamina box-set") throw std::runtime_error("another file");
            p.s = Setup::from(*o);
            for (const auto& k : o->at("seeds").as_array()) p.seeds.push_back(k.to_number<long>());
        } catch (const std::exception&) {
            throw std::runtime_error("the settings of the set in " + folder.string() + " cannot be read");
        }
        const auto rest = std::stable_partition(p.seeds.begin(), p.seeds.end(), [&](long k) { return Box(folder, k, p.s).has_voids(); });
        p.done = size_t(rest - p.seeds.begin());
        return p;
    }
    int mesh() const {
        for (long k : seeds)
            if (const int m = Box(folder, k, s).mesh()) return m;
        return s.pm_factor * s.particles;
    }
};

// An output of the set beside one of its partner's that can be compared: at the same growth, or at the same redshift
struct Match {
    size_t of = 0, with = 0;
    const char* what = "";
};
std::vector<Match> matches(const Setup& s, const Setup& partner) {
    std::vector<Match> m;
    for (size_t j = 0; j < partner.redshifts.size(); j++)
        for (size_t i = 0; i < s.redshifts.size(); i++) {
            const double a = s.model.growth(s.redshifts[i]), b = partner.model.growth(partner.redshifts[j]);
            if (std::abs(a / b - 1.) < 1e-4) m.push_back({i, j, "growth"});
            else if (std::abs(s.redshifts[i] - partner.redshifts[j]) < 1e-6) m.push_back({i, j, "redshift"});
        }
    return m;
}

// (streams that were counted with other particles are not compared)
bool same_streams(const Setup& s, const Setup& partner) { return s.streams_mpc > 0 && fmt_g(s.streams_mpc, 6) == fmt_g(partner.streams_mpc, 6); }

// What changes from the partner to this set, for the boxes that both have finished
void compare(const fs::path& set, const Setup& s, const std::vector<long>& seeds, const Partner& partner) {
    SetPair p;
    for (long k : seeds)
        if (Box(partner.folder, k, partner.s).has_voids()) p.seeds.push_back(k);
    const std::string with = partner.folder.filename().string();
    if (p.seeds.empty()) return say("lamina box-set: nothing to compare yet: " + with + " has none of these boxes finished");
    p.model = s.model, p.model_with = partner.s.model, p.folder_with = partner.folder.generic_string();
    for (const Match& m : matches(s, partner.s))
        for (double sg : s.smooth_mpc) {
            p.of.clear(), p.with.clear();
            for (long k : p.seeds) {
                p.of.push_back(Box(set, k, s).tables(m.of, sg)), p.with.push_back(Box(partner.folder, k, partner.s).tables(m.with, sg));
                if (!same_streams(s, partner.s)) p.of.back().streams.clear();
            }
            p.z = s.redshifts[m.of], p.z_with = partner.s.redshifts[m.with], p.sigma_mpc = sg, p.match = m.what;
            const fs::path out = set / "pairs" / ("z" + fixed(p.z, 2) + "_with_z" + fixed(p.z_with, 2) + "_s" + fmt_g(sg, 4) + ".h5");
            fs::create_directories(out.parent_path());
            const std::string line = compare_sets(p, out.string());
            say("lamina box-set: " + s.model.words(partner.s.model) + " at z = " + fixed(p.z, 2) + " against " + with + " at z = " + fixed(p.z_with, 2) + " (the same " + p.match + "), " +
                fmt_g(sg, 4) + " Mpc, " + line + " -> " + out.string());
        }
}

}  // namespace

int run_box_set(int argc, char** argv) {
    std::string folder, sim = "TNG300", redshifts = "0", smooth, seeds_arg, keep = "snapshots", monofonic, ps, pair, match = "growth";
    double box = 0, min_free = 20, restart_minutes = -1, streams_mpc = 0;
    int and_boxes = 0;
    long first_seed = 1001;
    int boxes = 0, particles = 0, grid = 0, pm_steps = 80, pm_factor = 0, threads = 0;
    bool plan = false, only_combine = false, no_velocity = false, no_dark_energy = false;
    SetModel model;
    po::options_description opts(
        "lamina box-set <folder> --boxes N [--sim TNG300|TNG100|TNG50|Gpc] [--redshifts LIST] [options]\n\n"
        "Many boxes of one size, each with a seed of its own: simulated, gridded and searched for voids one after the other, "
        "and their voids combined, with errors from the scatter between the boxes. The same command goes on with a stopped "
        "set; a larger --boxes adds boxes.\n\n"
        "lamina box-set <folder> --pair <set> --no-dark-energy: the boxes of another set once more from the same starts, in "
        "another universe, and what that changes in the voids, with errors from the scatter between the pairs.\n\n"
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
        ("multistream", po::value(&streams_mpc), "the multi-stream volume of each box, from particles that started this many Mpc "
                                                 "apart (default: 3 times their distance; 0: not measured, "
                                                 "the default for 24^3 particles or fewer)")
        ("no-velocity", po::bool_switch(&no_velocity), "leave the velocity grid and the voids' velocity profiles out")
        ("keep", po::value(&keep), "what stays of each box: tables, snapshots (default), grids (snapshots too) or all (the "
                                   "initial conditions too); less than before removes files")
        ("min-free-gb", po::value(&min_free), "stop before a box that would leave less than this free (default 20)")
        ("pair", po::value(&pair), "another set's folder: the same boxes in this set's universe, and the two compared")
        ("match", po::value(&match), "with --pair, the outputs at the partner's growth (default), its redshifts, or both: growth, redshift or both")
        ("no-dark-energy", po::bool_switch(&no_dark_energy), "matter alone (as the next four: lamina twin's)")
        ("w0", po::value(&model.de.w0), "dark energy's w(a) = w0 + wa (1 - a) (default -1)")
        ("wa", po::value(&model.de.wa), "(default 0)")
        ("omega-m", po::value(&model.omega_m), "Omega_m today, in a flat universe (default 0.3089)")
        ("sigma-8", po::value(&model.sigma_8), "sigma_8 today, as with a cosmological constant (default 0.8159)")
        ("pm-steps", po::value(&pm_steps), "lamina twin's --pm-steps (default 80)")
        ("pm-factor", po::value(&pm_factor), "mesh cells per particle spacing: 1 to 4 (default: by the memory)")
        ("restart-minutes", po::value(&restart_minutes), "minutes between a run's restart files; 0: none")
        ("monofonic", po::value(&monofonic), "the monofonIC program (default 'monofonIC' in PATH)")
        ("ps-dtfe", po::value(&ps), "the PS-DTFE program (default: the one beside lamina)")
        ("threads", po::value(&threads), "threads (default: all cores)")
        ("combine", po::bool_switch(&only_combine), "only combine the boxes that are done")
        ("verbose", kVerboseHelp)
        ("plan", po::bool_switch(&plan), "say what the set needs (memory, disk) and stop")
        ("and-boxes", po::value(&and_boxes), "with --plan: count this many boxes more in the disk and the time, those of a set still to be paired with it");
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
        const fs::path root = fs::absolute(folder), file = root / "set.json", real = fs::weakly_canonical(root);       // ('pair' is seen from there)
        if (std::find(kKeep.begin(), kKeep.end(), keep) == kKeep.end())
            throw std::runtime_error("--keep takes tables, snapshots, grids or all");
        if (and_boxes < 0 || (and_boxes && !plan)) throw std::runtime_error("--and-boxes takes a number of boxes, with --plan");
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
                if (const json::value* v = o->if_contains("pair"); v && pair.empty()) pair = (real / json::value_to<std::string>(*v)).lexically_normal().string();
                if (!s.redshifts.empty() && s.redshifts.front() >= s.model.start()) s = Setup(), seeds.clear();   // (no box of it could be made)
            } catch (const std::exception&) {              // (a key that is missing or of another type)
                throw std::runtime_error(bad);
            }
        } else if (fs::exists(file)) {
            throw std::runtime_error(bad);
        } else if (only_combine) {
            throw std::runtime_error("no " + file.string() + ": no set to combine");
        }
        const bool is_new = seeds.empty();
        std::optional<Partner> partner;
        std::string apart;                     // why this set is not compared with the one it was paired with
        const bool now = is_new || vm.count("pair");
        auto no_partner = [&](const std::string& why) {        // (a change in that set must not stop this one, only the comparison)
            if (now) throw std::runtime_error(why);
            partner.reset(), apart = why;
        };
        if (!pair.empty()) {
            const fs::path at = fs::absolute(pair).lexically_normal();
            pair = (at.has_filename() ? at : at.parent_path()).string();
            std::error_code ec;
            if (fs::equivalent(pair, root, ec)) throw std::runtime_error("--pair takes another set");
            try {
                partner = Partner::at(pair);
            } catch (const std::exception& e) {
                no_partner(e.what());
            }
        }
        {
            Setup w = s;
            if (is_new && partner) w = partner->s;
            const bool had = !is_new || partner;                     // settings are there: the set's, or its partner's
            if (had) {   // options given again must be the set's own
                if (vm.count("sim") && !vm.count("box")) w.sim = sim;
            } else {
                w.sim = vm.count("box") ? "custom" : sim;
            }
            const TwinPreset* p = twin_preset(w.sim);
            if (vm.count("box")) w.sim = "custom", w.box = box;
            else if (p) w.box = p->box;
            else if (!had) throw std::runtime_error("unknown --sim '" + sim + "' (TNG300, TNG100, TNG50 or Gpc; else --box and --particles)");
            if (vm.count("particles")) w.particles = particles;
            else if (!had) w.particles = p ? p->particles : 0;
            if (is_new || no_dark_energy || vm.count("w0") || vm.count("wa") || vm.count("omega-m") || vm.count("sigma-8")) {
                if (no_dark_energy && !model.de.lambda()) throw std::runtime_error("--no-dark-energy goes without --w0 and --wa");
                // (what is not given stays the set's own, or its partner's in a new one)
                if (vm.count("omega-m")) w.model.omega_m = model.omega_m;
                if (vm.count("sigma-8")) w.model.sigma_8 = model.sigma_8;
                if (no_dark_energy) w.model.dark_energy = false, w.model.de = DarkEnergy();
                else if (vm.count("w0") || vm.count("wa")) {
                    w.model.dark_energy = true;
                    if (is_new || vm.count("w0")) w.model.de.w0 = model.de.w0;
                    if (is_new || vm.count("wa")) w.model.de.wa = model.de.wa;
                }
            }
            if (match != "growth" && match != "redshift" && match != "both") throw std::runtime_error("--match takes growth, redshift or both");
            if (partner && !vm.count("redshifts") && (is_new || vm.count("match"))) {
                std::vector<double> at;
                const auto& of = partner->s.redshifts;
                for (double z : of) {
                    if (match != "growth") at.push_back(z);
                    if (match == "redshift") continue;
                    const auto same = w.model.redshift_of_growth(partner->s.model.growth(z));
                    if (!same) throw std::runtime_error("with " + w.model.words(partner->s.model) + " the growth of z = " + fmt_g(z, 6) + " is never reached: --match redshift, or give --redshifts");
                    // (one table for two redshifts this close: the partner's own)
                    if (match == "both" && std::any_of(of.begin(), of.end(), [&](double k) { return fixed(k, 2) == fixed(*same, 2) || std::abs(k - *same) < 0.005; })) continue;
                    at.push_back(*same);
                }
                for (double z : at)
                    if (!is_new && std::none_of(w.redshifts.begin(), w.redshifts.end(), [&](double k) { return std::abs(k - z) < 1e-4 * (1 + z); }))
                        throw std::runtime_error("this set has no output at z = " + fmt_g(z, 6) + " for --match " + match + ": choose another folder for it");
                if (is_new) redshifts.clear();
                for (double z : is_new ? at : std::vector<double>()) redshifts += (redshifts.empty() ? "" : ",") + fmt_g(z, 9);
            }
            if (is_new || vm.count("redshifts")) {
                w.redshifts = parse_list(redshifts, "--redshifts");
                std::sort(w.redshifts.begin(), w.redshifts.end(), std::greater<double>());
                w.redshifts.erase(std::unique(w.redshifts.begin(), w.redshifts.end()), w.redshifts.end());
            }
            if (!had || vm.count("smooth-mpc")) {
                w.smooth_mpc = parse_list(smooth, "--smooth-mpc");
                if (w.smooth_mpc.empty()) w.smooth_mpc = {std::min(kSmoothMpc, std::round(w.box_mpc() / 51.2 * 1e4) / 1e4)};
            }
            if (vm.count("grid")) w.grid = grid;
            else if (!had) w.grid = set_grid(w.particles);
            if (!had || vm.count("pm-steps")) w.pm_steps = pm_steps;
            if (!had || vm.count("pm-factor")) w.pm_factor = pm_factor;
            if (!had || no_velocity) w.velocity = !no_velocity;
            w.box = std::stod(fmt_g(w.box, 6));   // (the digits lamina twin writes for monofonIC, and so the snapshots')
            if (!(w.box > 0)) throw std::runtime_error("--box takes a size in Mpc/h");
            if (w.particles < 8 || w.particles % 2) throw std::runtime_error("--particles must be even (and is needed with --box)");
            if (vm.count("multistream")) w.streams_mpc = streams_mpc;
            else if (is_new && !(w.streams_mpc > 0) && w.particles > 24)      // (3 distances in fewer are over an eighth of the box)
                w.streams_mpc = std::stod(fmt_g(3 * w.box_mpc() / w.particles, 4));
            if (w.streams_mpc != 0. && !(w.streams_mpc < w.box_mpc() / 8 && std::llround(w.box_mpc() / std::max(w.streams_mpc, 1e-9)) <= w.particles))
                throw std::runtime_error("--multistream takes a length in Mpc from the particles' distance (" + fmt_g(w.box_mpc() / w.particles, 3) + ") to an eighth of the box, or 0");
            if (w.redshifts.empty() || !(w.redshifts.back() > -0.99)) throw std::runtime_error("--redshifts takes one or more redshifts above -0.99");
            if (const double from = w.model.start(); w.redshifts.front() >= from)
                throw std::runtime_error("redshift " + fmt_g(w.redshifts.front(), 6) + " is too high: the boxes start at z = " + fmt_g(from, 6));
            for (double v : w.smooth_mpc)
                if (!(v > 0 && v < w.box_mpc() / 4)) throw std::runtime_error("--smooth-mpc takes lengths in Mpc, well under the box");
            std::set<std::string> tags;   // (the tables' names: the redshift to 2 decimals, the smoothing to 4 digits)
            for (double z : w.redshifts)
                for (double v : w.smooth_mpc)
                    if (!tags.insert(tag(z, v)).second)
                        throw std::runtime_error("give redshifts at least 0.01 apart and smoothing lengths that differ in 4 digits");
            if (w.grid < 32 || w.grid > 4096) throw std::runtime_error("--grid takes 32 to 4096 cells per axis");
            if (!is_new) {
                bool counted = false;                       // (the spacing can be chosen until a box has counted its streams)
                for (long k : seeds)
                    for (size_t i = 0; i < s.redshifts.size(); i++)
                        for (double sg : s.smooth_mpc) counted = counted || !Box(root, k, s).tables(i, sg).streams.empty();
                if (const std::string other = Setup::other(s.to_json(), w.to_json(), counted ? std::set<std::string>{} : std::set<std::string>{"multistream_mpc"}); !other.empty())
                    throw std::runtime_error("this set was started with other settings (" + other + "): use the same, or choose another folder");
            }
            if (partner) {
                const std::string name = partner->folder.filename().string();
                std::set<std::string> free = {"sim", "redshifts", "velocity", "cosmology", "pm_factor"};       // (the meshes: below)
                if (!is_new || !(partner->s.streams_mpc > 0 && w.streams_mpc > 0)) free.insert("multistream_mpc");
                if (const std::string other = Setup::other(partner->s.to_json(), w.to_json(), free); !other.empty()) no_partner("the two sets differ in more than their universe: " + name + " has " + other);
                else if (w.model == partner->s.model) no_partner(name + " has the same universe: give --no-dark-energy, --w0, --wa, --omega-m or --sigma-8");
                else if (matches(w, partner->s).empty()) no_partner("no output of this set has the redshift or the growth of one of " + name + "'s");
            }
            s = w;
        }
        // the seeds: those the set has, then new ones
        bool fresh = seeds.empty();            // nothing of the set is there yet
        std::vector<long> want = seeds;
        for (double v : parse_list(seeds_arg, "--seeds"))
            if (std::find(want.begin(), want.end(), long(v)) == want.end()) want.push_back(long(v));
        if (!seeds_arg.empty() && !vm.count("boxes")) boxes = int(want.size());
        if (partner) {                         // (its boxes first, those that are done before the others)
            if (is_new && seeds_arg.empty() && !vm.count("boxes")) boxes = int(partner->done ? partner->done : partner->seeds.size());
            for (long k : partner->seeds)
                if (int(want.size()) < boxes && std::find(want.begin(), want.end(), k) == want.end()) want.push_back(k);
        }
        if (!only_combine && !boxes && seeds_arg.empty() && seeds.empty()) throw std::runtime_error("--boxes takes how many boxes the set is to have");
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
        if (partner) {                         // (other forces would pass for the other universe's)
            const int with = partner->mesh();
            if (!mesh) mesh = with;
            else if (with && with != mesh) no_partner("the two sets differ in more than their universe: the forces of " + partner->folder.filename().string() + " are from a " + std::to_string(with) + "^3 mesh, not " + std::to_string(mesh) + "^3");
        }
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
            if (partner) compare(root, s, d, *partner);
            else if (!apart.empty()) say("lamina box-set: not compared with " + fs::path(pair).filename().string() + ": " + apart + " (a set that moved: --pair FOLDER)");
        };
        auto with_voids = [&] {
            std::vector<long> d;
            for (long v : seeds)
                if (Box(root, v, s).has_voids()) d.push_back(v);
            return d;
        };
        if (only_combine) {
            const auto d = with_voids();
            if (d.empty()) throw std::runtime_error("no box of the set is done yet");
            combine_all(d);
            return 0;
        }

        // what lamina twin says to this universe, before anything is written
        if (is_new && !s.model.usual()) {
            Programs p;
            p.lamina = self_exe_path(), p.pm_factor = mesh / s.particles;
            ChildSpec spec;
            spec.argv = Box(root, seeds.front(), s).twin(p);
            spec.argv.push_back("--plan");
            spec.pipe_stdout = spec.stderr_to_stdout = true;
            Child c(spec);
            std::string line, last;
            while (c.read_line(line)) last = line;
            while (!last.empty() && last.back() == '\n') last.pop_back();
            if (c.wait() != 0) throw std::runtime_error(last.rfind("lamina twin: ", 0) == 0 ? last.substr(13) : last);
        }
        // the disk: what every box leaves, and what the largest moment of one box adds (the initial conditions as monofonIC
        // writes them beside their smaller copy, or the snapshots with a restart file and the one it replaces, or one output's grids)
        const double n3 = std::pow(double(s.particles), 3), cells = std::pow(double(s.grid), 3), nz = double(s.redshifts.size());
        const double snap = pm_snapshot_bytes(true) * n3 / 1e9, grids = 4e-9 * cells * (s.velocity ? 5 : 2);
        const double left = keep == "tables" ? 0. : nz * snap + (keep == "snapshots" ? 0. : nz * grids) + (keep == "all" ? snap : 0.);
        const double most = std::max({28e-9 * n3 + snap, snap + nz * snap + (restart_minutes == 0. ? 0. : 48e-9 * n3),
                                      snap + nz * snap + (keep == "grids" || keep == "all" ? nz : 1.) * grids * 1.1});
        const size_t todo = seeds.size() - finished().size(), both = todo + size_t(and_boxes);       // (with another set's to come)
        auto g3 = [](double v) { return fmt_g(v, 3); };
        if (!plan) say(version_line());
        say("lamina box-set: " + std::to_string(seeds.size()) + (seeds.size() == 1 ? " box of " : " boxes of ") + fmt_g(s.box, 6) + " Mpc/h (" + fmt_g(s.box_mpc(), 4) + " Mpc), " +
            std::to_string(s.particles) + "^3 particles each, together the volume of one " +
            fmt_g(s.box_mpc() * std::cbrt(double(seeds.size())), 4) + " Mpc box; " + std::to_string(todo) + " to do");
        if (!s.model.usual() || partner) {
            std::string z;
            if (partner)
                for (const Match& m : matches(s, partner->s))
                    z += (z.empty() ? "" : ", ") + ("its z = " + fixed(partner->s.redshifts[m.with], 2) + " with z = " + fixed(s.redshifts[m.of], 2) + " here (the same " + m.what + ")");
            const SetModel other = partner ? partner->s.model : SetModel();
            say("  universe: " + (s.model.usual() ? s.model.words(other) : s.model.words()) + (partner ? "; compared with " + partner->folder.filename().string() + " (" + std::to_string(partner->done) + " boxes done): " + z : std::string()));
            if (partner && s.streams_mpc > 0 && partner->s.streams_mpc > 0 && !same_streams(s, partner->s))
                say("  multi-stream volume: counted from particles " + fmt_g(partner->s.streams_mpc, 4) + " Mpc apart in " + partner->folder.filename().string() + ", " + fmt_g(s.streams_mpc, 4) +
                    " here, so the cells that a fold reaches are compared");
            else if (partner && s.streams_mpc > 0 && !(partner->s.streams_mpc > 0))
                say("  multi-stream volume: not counted in " + partner->folder.filename().string() + ", so the cells that a fold reaches are compared (a --boxes " + std::to_string(partner->seeds.size()) +
                    " --multistream " + fmt_g(s.streams_mpc, 4) + " for that set adds it: its boxes are made again)");
        }
        const double ram = physical_memory_bytes() / gb::kMemory;
        const int cells_pm = pm_mesh_size(mesh > 0 ? double(mesh) / s.particles : pm_mesh_factor(s.particles, ram), s.particles);
        // the largest of a box's three steps: its initial conditions, its run and its grids (ps_lattice_plan.h's least)
        const double start = monofonic_memory_gb(n3), solver = pm_memory_gb(n3, cells_pm, threads > 0 ? threads : usable_threads()), cut = (24.2 * n3 + 1e9) / gb::kMemory;
        const double needed = std::max({start, solver, cut});
        say(plan_lines::memory(needed, ram));
        say("  disk: " + (left > 0 ? g3(left * double(both)) + " GB in all, " + g3(left) + " GB a box (" + g3(most) + " GB while one runs)"
                                  : g3(most) + " GB while a box runs, then only its tables"));
        times::Timing work;            // (one box, all of it)
        work.kind = "box", work.engine = "CPU", work.particles = n3, work.cells = cells;
        work.like = std::to_string(s.redshifts.size()) + " redshifts, " + std::to_string(s.smooth_mpc.size()) + " smoothings" + (s.velocity ? ", velocities" : "");
        if (const auto t = times::expect(work); t && both) {
            auto all = *t;
            all.seconds *= double(both);
            say("  time: " + (both > 1 ? times::about(*t) + " a box, " + times::duration(all.seconds) + " in all" : times::about(all)));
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
        if (const double f = free_gb(); f - min_free < left * double(both > 0 ? both - 1 : 0) + (both ? most : 0)) {
            const long room = std::max(0L, left > 0 ? long((f - min_free - most) / left) + (f - min_free >= most) : f - min_free >= most ? long(both) : 0L);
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
        if (!pair.empty()) {                   // (as seen from this folder where the two share a disk's folder: they can move together)
            const fs::path to = fs::weakly_canonical(pair), at = to.lexically_relative(real);
            js["pair"] = at.empty() || std::count(at.begin(), at.end(), "..") > 2 ? to.generic_string() : at.generic_string();
        }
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
                combine_all(with_voids());   // (after every box: the set so far can be looked at)
                combined = true;
            } else if (vm.count("keep")) {
                b.clean(keep);   // (a smaller --keep than last time, said now: the files go)
            }
        }
        if (!combined) combine_all(with_voids());
        say("lamina box-set: done; the combined tables are in " + (root / "combined").string() + (partner ? ", the comparison in " + (root / "pairs").string() : std::string()) +
            peak_memory());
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
