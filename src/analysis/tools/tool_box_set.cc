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

#include "../sim/box_set_pairs.h"
#include "../base/cli.h"
#include "../base/h5util.h"
#include "../base/npstats.h"
#include "../base/plan_lines.h"
#include "../base/proc.h"
#include "../runs/run_layout.h"
#include "../runs/run_times.h"
#include "../base/table_io.h"
#include "../grids/theory.h"
#include "tools.h"
#include "../sim/twin_pm.h"
#include "../runs/twin_presets.h"
#include "../base/util.h"
#include "../voids/void_source.h"
#include "../voids/void_stats.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
namespace po = boost::program_options;
const RunLines say;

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

    double box_mpc() const { return box / kTngH; }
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
        r.box = s_.box_mpc(), r.h = kTngH, r.particles = s_.particles;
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

// the tables of the set's boxes at one redshift and smoothing
struct Tables {
    std::vector<TableReader> pop, prof;
    double box = 0, vol = 0, z = 0;              // Mpc, Mpc^3
    std::string cosmo_source;
    theory::Cosmo cosmo;
    size_t n() const { return pop.size(); }
};

Tables open_tables(const fs::path& set, const Setup& s, const std::vector<long>& seeds, size_t zi, double sigma) {
    Tables t;
    for (long seed : seeds) {
        const Box b(set, seed, s);
        t.pop.emplace_back(b.table(zi, sigma, "population").string());
        t.prof.emplace_back(b.table(zi, sigma, "profiles").string());
    }
    t.box = t.pop[0].attr_f64("box_mpc"), t.vol = std::pow(t.box, 3.0), t.z = t.pop[0].attr_f64("redshift");
    t.cosmo = theory::read_cosmology(t.pop[0], &t.cosmo_source);
    return t;
}

// the volume with three streams or more, counted at points, where the boxes have it (NaN: a box from before the set counted them)
void write_streams(TableWriter& tw, const fs::path& set, const Setup& s, const std::vector<long>& seeds, size_t zi, double sigma) {
    std::vector<double> multi;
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
}

// the voids per box and the single-stream volume, their means and scatters beside Poisson's
struct Counts {
    MeanErr voids, single;
};

Counts write_counts(TableWriter& tw, const Tables& t, const fs::path& set, const Setup& s, const std::vector<long>& seeds, size_t zi,
                    double sigma) {
    std::vector<int64_t> counted;
    std::vector<double> cd, single, e_med, p_med;
    for (size_t b = 0; b < t.n(); b++) {
        counted.push_back(t.pop[b].attr_i64("n_counted"));
        cd.push_back(double(counted.back()));
        single.push_back(t.prof[b].attr_f64("single_box"));
        e_med.push_back(t.pop[b].f64("e_pct").at(1));
        p_med.push_back(t.pop[b].f64("p_pct").at(1));
    }
    tw.i64("voids_per_box", counted);
    tw.f64("single_stream_per_box", single);
    write_streams(tw, set, s, seeds, zi, sigma);
    const MeanErr nv = over_boxes(cd), ss = over_boxes(single), em = over_boxes(e_med), pm = over_boxes(p_med);
    tw.attr("voids_mean", nv.mean), tw.attr("voids_scatter", nv.scatter);
    tw.attr("single_stream_mean", ss.mean), tw.attr("single_stream_err", ss.err);
    tw.f64("e_median", {em.mean, em.err}), tw.f64("p_median", {pm.mean, pm.err});
    return {nv, ss};
}

// every void of the set, with the box it is in
void write_voids(TableWriter& tw, const Tables& t) {
    for (const char* k : {"r_v", "delta_counted", "r_v_sf", "e", "p", "delta_valid"}) {
        std::vector<double> all;
        std::vector<int64_t> of;
        for (size_t b = 0; b < t.n(); b++) {
            const std::vector<double> v = t.pop[b].f64(k);
            all.insert(all.end(), v.begin(), v.end());
            of.insert(of.end(), v.size(), int64_t(b));
        }
        tw.f64(k, all);
        if (std::string(k) != "delta_counted" && std::string(k) != "delta_valid" && std::string(k) != "p") tw.i64(std::string(k) + "_box", of);
    }
}

// counts per bin of each box as densities: their mean, its error, and the Poisson error of the same counts
template <class Width>
void write_pooled(TableWriter& tw, const Tables& t, const std::string& from, const std::string& to, size_t n, Width width) {
    const size_t nb = t.n();
    std::vector<double> per(nb * n), mean(n), err(n), scatter(n), poisson(n);
    std::vector<int64_t> total(n, 0);
    for (size_t b = 0; b < nb; b++) {
        const std::vector<int64_t> c = t.pop[b].i64(from);
        if (c.size() != n) throw std::runtime_error("the boxes' tables have different radius bins");
        for (size_t j = 0; j < n; j++) {
            per[b * n + j] = double(c[j]) / (t.vol * width(j));
            total[j] += c[j];
        }
    }
    for (size_t j = 0; j < n; j++) {
        std::vector<double> v(nb);
        for (size_t b = 0; b < nb; b++) v[b] = per[b * n + j];
        const MeanErr m = over_boxes(v);
        mean[j] = m.mean, err[j] = m.err, scatter[j] = m.scatter;
        poisson[j] = std::sqrt(double(total[j])) / (double(nb) * t.vol * width(j));
    }
    tw.i64(to + "_count", total);
    tw.f64(to, mean), tw.f64(to + "_err", err), tw.f64(to + "_scatter", scatter), tw.f64(to + "_poisson", poisson);
    tw.f64(to + "_boxes", per, {hsize_t(nb), hsize_t(n)});
}

// the size functions, dn/dlnR and n(> R)
void write_sizes(TableWriter& tw, const Tables& t) {
    const std::vector<double> edges = t.pop[0].f64("edges_mpc"), radii = t.pop[0].f64("radii_mpc");
    tw.f64("edges_mpc", edges);
    tw.f64("radii_mpc", radii);
    const auto dln = [&](size_t j) { return std::log(edges[j + 1] / edges[j]); };
    const auto one = [](size_t) { return 1.0; };
    write_pooled(tw, t, "abundance_count_bin", "dn_dlnr", edges.size() - 1, dln);          // every distinct void, by its R_v
    write_pooled(tw, t, "abundance_count_cum", "n_cum", radii.size(), one);
    write_pooled(tw, t, "sf_count_bin", "sf_dn_dlnr", edges.size() - 1, dln);              // by the radius linear theory is about
    write_pooled(tw, t, "sf_count_cum", "sf_n_cum", radii.size(), one);
    for (const char* k : {"sf_theory_r_mpc", "sf_theory_dn_dlnr", "sf_theory_dn_dlnr_binned", "sf_theory_n_cum"})
        if (t.pop[0].has(k)) tw.f64(k, t.pop[0].f64(k));
}

// the profiled voids of each box in bins of R_v
struct Profiled {
    std::vector<double> bins, edges;             // the shells, the bins of R_v
    std::vector<int64_t> count;
    std::vector<double> mean_r;
    std::vector<std::vector<double>> r;          // of each box
    size_t shells() const { return bins.size(); }
    size_t n() const { return count.size(); }
};

Profiled profiled_voids(const Tables& t) {
    Profiled p;
    p.bins = t.prof[0].f64("bins"), p.edges = t.prof[0].f64("default_edges");
    const size_t nb = t.n(), nr = p.edges.size() - 1;
    p.count.assign(nr, 0), p.mean_r.assign(nr, 0.), p.r.resize(nb);
    for (size_t b = 0; b < nb; b++) {
        p.r[b] = t.prof[b].f64("r_mpc");
        for (double v : p.r[b])
            for (size_t i = 0; i < nr; i++)
                if (v >= p.edges[i] && v < p.edges[i + 1]) p.count[i]++, p.mean_r[i] += v;
    }
    for (size_t i = 0; i < nr; i++) p.mean_r[i] = p.count[i] ? p.mean_r[i] / double(p.count[i]) : NAN;
    return p;
}

// one stacked profile: the mean over all voids of each bin, its error from leaving out one box at a time
struct Stacked {
    std::vector<double> mean, err;               // (bins of R_v, shells)
};

Stacked stack(const Tables& t, const Profiled& p, const std::string& k, const std::vector<long>& seeds) {
    const size_t nb = t.n(), nr = p.n(), ns = p.shells();
    const std::string name = "profile_" + k;
    Stacked out;
    out.mean.assign(nr * ns, NAN), out.err.assign(nr * ns, NAN);
    std::vector<double> sum(nb * nr * ns, 0.), num(nb * nr * ns, 0.);
    for (size_t b = 0; b < nb; b++) {
        if (p.r[b].empty()) continue;
        if (!t.prof[b].has(name)) throw std::runtime_error("the profiles of seed " + std::to_string(seeds[b]) + " hold no " + k + ", those of other boxes do");
        const std::vector<double> v = t.prof[b].f64(name);
        if (v.size() != p.r[b].size() * ns) throw std::runtime_error("the boxes' profiles have different shells");
        for (size_t q = 0; q < p.r[b].size(); q++)
            for (size_t i = 0; i < nr; i++) {
                if (!(p.r[b][q] >= p.edges[i] && p.r[b][q] < p.edges[i + 1])) continue;
                for (size_t j = 0; j < ns; j++)
                    if (const double x = v[q * ns + j]; std::isfinite(x)) sum[(b * nr + i) * ns + j] += x, num[(b * nr + i) * ns + j] += 1.;
            }
    }
    for (size_t i = 0; i < nr; i++)
        for (size_t j = 0; j < ns; j++) {
            double S = 0, N = 0;
            for (size_t b = 0; b < nb; b++) S += sum[(b * nr + i) * ns + j], N += num[(b * nr + i) * ns + j];
            if (N <= 0) continue;
            out.mean[i * ns + j] = S / N;
            std::vector<double> left;
            size_t with = 0;   // the boxes with a void here: one alone says nothing about the scatter between them
            for (size_t b = 0; b < nb; b++) {
                const double n = N - num[(b * nr + i) * ns + j];
                with += num[(b * nr + i) * ns + j] > 0;
                if (n > 0) left.push_back((S - sum[(b * nr + i) * ns + j]) / n);
            }
            if (with >= 2) out.err[i * ns + j] = left_out_error(left);
        }
    return out;
}

void write_profiles(TableWriter& tw, const Tables& t, const std::vector<long>& seeds) {
    const Profiled p = profiled_voids(t);
    const size_t nb = t.n(), ns = p.shells(), nr = p.n();
    tw.f64("bins", p.bins);
    tw.f64("profile_edges", p.edges);
    tw.i64("profile_count", p.count);
    tw.f64("profile_mean_r_mpc", p.mean_r);
    std::vector<double> density;
    for (const char* k : {"density", "v_r", "single"}) {
        const std::string name = std::string("profile_") + k;
        // (a box without a profiled void has no velocity or single-stream profiles)
        bool any = false;
        for (size_t b = 0; b < nb; b++) any = any || (!p.r[b].empty() && t.prof[b].has(name));
        if (!any) continue;
        const Stacked f = stack(t, p, k, seeds);
        tw.f64(k, f.mean, {hsize_t(nr), hsize_t(ns)});
        tw.f64(std::string(k) + "_err", f.err, {hsize_t(nr), hsize_t(ns)});
        if (std::string(k) == "density") density = f.mean;
        if (std::string(k) == "v_r" && std::isfinite(t.z)) {   // linear theory of the stacked density
            std::vector<double> lin(nr * ns, NAN);
            for (size_t i = 0; i < nr; i++) {
                if (!p.count[i]) continue;
                const std::vector<double> v = linear_v_r(p.bins, &density[i * ns], p.mean_r[i], t.z, t.cosmo);
                std::copy(v.begin(), v.end(), lin.begin() + long(i * ns));
            }
            tw.f64("v_r_linear", lin, {hsize_t(nr), hsize_t(ns)});
        }
    }
}

// All boxes of one redshift and smoothing in one table.
void combine(const fs::path& set, const Setup& s, const std::vector<long>& seeds, size_t zi, double sigma) {
    const Tables t = open_tables(set, s, seeds, zi, sigma);
    const size_t nb = t.n();
    const fs::path out = set / "combined" / (tag(s.redshifts[zi], sigma) + ".h5");
    fs::create_directories(out.parent_path());
    TableWriter tw(out.string());
    tw.attr("format", "lamina-box-set-1");
    tw.attr("sim", s.sim);
    tw.attr("n_boxes", int64_t(nb));
    tw.attr("box_mpc", t.box);
    tw.attr("particles", int64_t(s.particles));
    tw.attr("n_grid", int64_t(s.grid));
    tw.attr("redshift", t.z);
    tw.attr("sigma_mpc", t.pop[0].attr_f64("sigma_mpc"));
    tw.attr("rv_sf_definition", t.pop[0].attr_str("rv_sf_definition"));
    theory::write_cosmology(tw, t.cosmo, t.cosmo_source);
    tw.i64("seeds", std::vector<int64_t>(seeds.begin(), seeds.end()));
    const Counts c = write_counts(tw, t, set, s, seeds, zi, sigma);
    write_voids(tw, t);
    write_sizes(tw, t);
    write_profiles(tw, t, seeds);
    tw.close();
    say("lamina box-set: z = " + fixed(s.redshifts[zi], 2) + ", " + fmt_g(sigma, 4) + " Mpc: " + std::to_string(nb) + " box" +
        (nb > 1 ? "es" : "") + ", " + fmt_g(c.voids.mean * double(nb), 8) + " voids, " + fmt_g(c.voids.mean, 4) + " a box" +
        (nb > 1 ? " (scatter " + fmt_g(c.voids.scatter, 3) + ", Poisson " + fmt_g(std::sqrt(c.voids.mean), 3) + ")" : std::string()) +
        ", " + fmt_g(100 * c.single.mean, 4) + (nb > 1 ? " +- " + fmt_g(100 * c.single.err, 2) : std::string()) +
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

// what a person asks for
struct Options {
    std::string folder, sim = "TNG300", redshifts = "0", smooth, seeds, keep = "snapshots", monofonic, ps, pair, match = "growth";
    double box = 0, min_free = 20, restart_minutes = -1, streams_mpc = 0;
    int and_boxes = 0;
    long first_seed = 1001;
    int boxes = 0, particles = 0, grid = 0, pm_steps = 80, pm_factor = 0, threads = 0;
    bool plan = false, only_combine = false, no_velocity = false, no_dark_energy = false;
    SetModel model;
    po::variables_map vm;
    bool given(const char* name) const { return vm.count(name); }
};

po::options_description options_of(Options& o) {
    po::options_description opts(
        "lamina box-set <folder> --boxes N [--sim TNG300|TNG100|TNG50|Gpc] [--redshifts LIST] [options]\n\n"
        "Many boxes of one size, each with a seed of its own: simulated, gridded and searched for voids one after the other, "
        "and their voids combined, with errors from the scatter between the boxes. The same command goes on with a stopped "
        "set; a larger --boxes adds boxes.\n\n"
        "lamina box-set <folder> --pair <set> --no-dark-energy: the boxes of another set once more from the same starts, in "
        "another universe, and what that changes in the voids, with errors from the scatter between the pairs.\n\n"
        "Options");
    opts.add_options()("help,h", "this help")
        ("boxes", po::value(&o.boxes), "how many boxes the set is to have")
        ("sim", po::value(&o.sim), "a box's size and particles: TNG300 (default), TNG100, TNG50 or Gpc (680 Mpc/h)")
        ("box", po::value(&o.box), "the size of a box in Mpc/h instead")
        ("particles", po::value(&o.particles), "particles per axis, even (default: the size's own, 624 for TNG300)")
        ("first-seed", po::value(&o.first_seed), "the first box's seed (default 1001); the others count up from it")
        ("seeds", po::value(&o.seeds), "the seeds themselves instead, comma separated")
        ("redshifts", po::value(&o.redshifts), "output redshifts, comma separated (default 0)")
        ("smooth-mpc", po::value(&o.smooth), "the voids' smoothing lengths in Mpc, comma separated (default 5.91, or a 51st of a "
                                             "smaller box)")
        ("grid", po::value(&o.grid), "the density grid's cells per axis (default 1024; 512 or 256 for few particles)")
        ("multistream", po::value(&o.streams_mpc), "the multi-stream volume of each box, from particles that started this many Mpc "
                                                   "apart (default: 3 times their distance; 0: not measured, "
                                                   "the default for 24^3 particles or fewer)")
        ("no-velocity", po::bool_switch(&o.no_velocity), "leave the velocity grid and the voids' velocity profiles out")
        ("keep", po::value(&o.keep), "what stays of each box: tables, snapshots (default), grids (snapshots too) or all (the "
                                     "initial conditions too); less than before removes files")
        ("min-free-gb", po::value(&o.min_free), "stop before a box that would leave less than this free (default 20)")
        ("pair", po::value(&o.pair), "another set's folder: the same boxes in this set's universe, and the two compared")
        ("match", po::value(&o.match), "with --pair, the outputs at the partner's growth (default), its redshifts, or both: growth, redshift or both")
        ("no-dark-energy", po::bool_switch(&o.no_dark_energy), "matter alone (as the next four: lamina twin's)")
        ("w0", po::value(&o.model.de.w0), "dark energy's w(a) = w0 + wa (1 - a) (default -1)")
        ("wa", po::value(&o.model.de.wa), "(default 0)")
        ("omega-m", po::value(&o.model.omega_m), "Omega_m today, in a flat universe (default 0.3089)")
        ("sigma-8", po::value(&o.model.sigma_8), "sigma_8 today, as with a cosmological constant (default 0.8159)")
        ("pm-steps", po::value(&o.pm_steps), "lamina twin's --pm-steps (default 80)")
        ("pm-factor", po::value(&o.pm_factor), "mesh cells per particle spacing: 1 to 4 (default: by the memory)")
        ("restart-minutes", po::value(&o.restart_minutes), "minutes between a run's restart files; 0: none")
        ("monofonic", po::value(&o.monofonic), "the monofonIC program (default 'monofonIC' in PATH)")
        ("ps-dtfe", po::value(&o.ps), "the PS-DTFE program (default: the one beside lamina)")
        ("threads", po::value(&o.threads), "threads (default: all cores)")
        ("combine", po::bool_switch(&o.only_combine), "only combine the boxes that are done")
        ("verbose", kVerboseHelp)
        ("plan", po::bool_switch(&o.plan), "say what the set needs (memory, disk) and stop")
        ("and-boxes", po::value(&o.and_boxes), "with --plan: count this many boxes more in the disk and the time, those of a set still to be paired with it");
    return opts;
}

// a set as its folder holds it, with what this call adds
struct Set {
    fs::path root, file, real;                   // the folder, its set.json, the folder without links ('pair' is seen from there)
    std::optional<json::value> old;              // set.json as it was
    Setup s;
    std::vector<long> seeds;
    bool is_new = true;                          // it had no boxes yet
    std::string keep, pair;
    std::optional<Partner> partner;
    bool must_pair = false;                      // the partner is this call's own wish
    std::string apart;                           // why this set is not compared with the one it was paired with
    int mesh = 0;                                // cells per axis of the boxes' gravity mesh (0: not chosen yet)

    void no_partner(const std::string& why) {    // (a change in that set must not stop this one, only the comparison)
        if (must_pair) throw std::runtime_error(why);
        partner.reset(), apart = why;
    }
    Box box(long seed) const { return Box(root, seed, s); }
    size_t done() const {
        return size_t(std::count_if(seeds.begin(), seeds.end(), [&](long v) { return box(v).done(); }));
    }
    std::vector<long> with_voids() const {
        std::vector<long> d;
        std::copy_if(seeds.begin(), seeds.end(), std::back_inserter(d), [&](long v) { return box(v).has_voids(); });
        return d;
    }
    void combine_all() const {
        const std::vector<long> d = with_voids();
        for (size_t i = 0; i < s.redshifts.size(); i++)
            for (double sg : s.smooth_mpc) combine(root, s, d, i, sg);
        if (partner) compare(root, s, d, *partner);
        else if (!apart.empty()) say("lamina box-set: not compared with " + fs::path(pair).filename().string() + ": " + apart + " (a set that moved: --pair FOLDER)");
    }
};

// What set.json holds, when there is one: a set is one experiment and keeps the settings of its first call.
void read_set(const Options& o, Set& set) {
    const std::string bad = "the settings of the set in this folder cannot be read: choose another folder";
    set.old = read_json_file(set.file.string());
    if (const json::object* was = set.old ? set.old->if_object() : nullptr; was && was->contains("made_by") && was->at("made_by") == "lamina box-set") {
        try {
            set.s = Setup::from(*was);
            for (const auto& v : was->at("seeds").as_array()) set.seeds.push_back(v.to_number<long>());
            if (const json::value* v = was->if_contains("keep"); v && !o.given("keep")) set.keep = json::value_to<std::string>(*v);
            if (const json::value* v = was->if_contains("pair"); v && set.pair.empty()) set.pair = (set.real / json::value_to<std::string>(*v)).lexically_normal().string();
            if (!set.s.redshifts.empty() && set.s.redshifts.front() >= set.s.model.start()) set.s = Setup(), set.seeds.clear();   // (no box of it could be made)
        } catch (const std::exception&) {              // (a key that is missing or of another type)
            throw std::runtime_error(bad);
        }
    } else if (fs::exists(set.file)) {
        throw std::runtime_error(bad);
    } else if (o.only_combine) {
        throw std::runtime_error("no " + set.file.string() + ": no set to combine");
    }
    set.is_new = set.seeds.empty();
}

void find_partner(Set& set) {
    const fs::path at = fs::absolute(set.pair).lexically_normal();
    set.pair = (at.has_filename() ? at : at.parent_path()).string();
    std::error_code ec;
    if (fs::equivalent(set.pair, set.root, ec)) throw std::runtime_error("--pair takes another set");
    try {
        set.partner = Partner::at(set.pair);
    } catch (const std::exception& e) {
        set.no_partner(e.what());
    }
}

// dark energy, Omega_m and sigma_8: what is not given stays the set's own, or its partner's in a new one
void take_universe(const Options& o, bool is_new, Setup& w) {
    if (!is_new && !o.no_dark_energy && !o.given("w0") && !o.given("wa") && !o.given("omega-m") && !o.given("sigma-8")) return;
    if (o.no_dark_energy && !o.model.de.lambda()) throw std::runtime_error("--no-dark-energy goes without --w0 and --wa");
    if (o.given("omega-m")) w.model.omega_m = o.model.omega_m;
    if (o.given("sigma-8")) w.model.sigma_8 = o.model.sigma_8;
    if (o.no_dark_energy) w.model.dark_energy = false, w.model.de = DarkEnergy();
    else if (o.given("w0") || o.given("wa")) {
        w.model.dark_energy = true;
        if (is_new || o.given("w0")) w.model.de.w0 = o.model.de.w0;
        if (is_new || o.given("wa")) w.model.de.wa = o.model.de.wa;
    }
}

// the partner's outputs as redshifts of this set: those of the same growth, the same redshifts, or both
std::vector<double> matched_redshifts(const std::string& match, const Setup& partner, const Setup& w) {
    std::vector<double> at;
    const auto& of = partner.redshifts;
    for (double z : of) {
        if (match != "growth") at.push_back(z);
        if (match == "redshift") continue;
        const auto same = w.model.redshift_of_growth(partner.model.growth(z));
        if (!same) throw std::runtime_error("with " + w.model.words(partner.model) + " the growth of z = " + fmt_g(z, 6) + " is never reached: --match redshift, or give --redshifts");
        // (one table for two redshifts this close: the partner's own)
        if (match == "both" && std::any_of(of.begin(), of.end(), [&](double k) { return fixed(k, 2) == fixed(*same, 2) || std::abs(k - *same) < 0.005; })) continue;
        at.push_back(*same);
    }
    return at;
}

void check_settings(const Setup& w) {
    if (w.particles < 8 || w.particles % 2) throw std::runtime_error("--particles must be even (and is needed with --box)");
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
}

// a set that is there keeps its settings
void check_against_set(const Set& set, const Setup& w) {
    if (set.is_new) return;
    bool counted = false;                        // (the spacing can be chosen until a box has counted its streams)
    for (long k : set.seeds)
        for (size_t i = 0; i < set.s.redshifts.size(); i++)
            for (double sg : set.s.smooth_mpc) counted = counted || !set.box(k).tables(i, sg).streams.empty();
    const std::set<std::string> free = counted ? std::set<std::string>{} : std::set<std::string>{"multistream_mpc"};
    if (const std::string other = Setup::other(set.s.to_json(), w.to_json(), free); !other.empty())
        throw std::runtime_error("this set was started with other settings (" + other + "): use the same, or choose another folder");
}

// the two sets of a pair differ in their universe alone, and have outputs to compare
void check_against_partner(Set& set, const Setup& w) {
    if (!set.partner) return;
    const Partner& partner = *set.partner;
    const std::string name = partner.folder.filename().string();
    std::set<std::string> free = {"sim", "redshifts", "velocity", "cosmology", "pm_factor"};       // (the meshes: choose_mesh)
    if (!set.is_new || !(partner.s.streams_mpc > 0 && w.streams_mpc > 0)) free.insert("multistream_mpc");
    if (const std::string other = Setup::other(partner.s.to_json(), w.to_json(), free); !other.empty())
        set.no_partner("the two sets differ in more than their universe: " + name + " has " + other);
    else if (w.model == partner.s.model) set.no_partner(name + " has the same universe: give --no-dark-energy, --w0, --wa, --omega-m or --sigma-8");
    else if (matches(w, partner.s).empty()) set.no_partner("no output of this set has the redshift or the growth of one of " + name + "'s");
}

// the settings the options ask for, on top of the set's own or a partner's
Setup settings_of(const Options& o, Set& set) {
    const bool is_new = set.is_new;
    const std::optional<Partner>& partner = set.partner;
    Setup w = is_new && partner ? partner->s : set.s;
    const bool had = !is_new || partner;         // settings are there: the set's, or its partner's
    if (!had) w.sim = o.given("box") ? "custom" : o.sim;
    else if (o.given("sim") && !o.given("box")) w.sim = o.sim;
    const TwinPreset* p = twin_preset(w.sim);
    if (o.given("box")) w.sim = "custom", w.box = o.box;
    else if (p) w.box = p->box;
    else if (!had) throw std::runtime_error("unknown --sim '" + o.sim + "' (TNG300, TNG100, TNG50 or Gpc; else --box and --particles)");
    if (o.given("particles")) w.particles = o.particles;
    else if (!had) w.particles = p ? p->particles : 0;
    take_universe(o, is_new, w);
    if (o.match != "growth" && o.match != "redshift" && o.match != "both") throw std::runtime_error("--match takes growth, redshift or both");
    std::string redshifts = o.redshifts;
    if (partner && !o.given("redshifts") && (is_new || o.given("match"))) {
        const std::vector<double> at = matched_redshifts(o.match, partner->s, w);
        for (double z : at)
            if (!is_new && std::none_of(w.redshifts.begin(), w.redshifts.end(), [&](double k) { return std::abs(k - z) < 1e-4 * (1 + z); }))
                throw std::runtime_error("this set has no output at z = " + fmt_g(z, 6) + " for --match " + o.match + ": choose another folder for it");
        if (is_new) redshifts.clear();
        for (double z : is_new ? at : std::vector<double>()) redshifts += (redshifts.empty() ? "" : ",") + fmt_g(z, 9);
    }
    if (is_new || o.given("redshifts")) {
        w.redshifts = parse_list(redshifts, "--redshifts");
        std::sort(w.redshifts.begin(), w.redshifts.end(), std::greater<double>());
        w.redshifts.erase(std::unique(w.redshifts.begin(), w.redshifts.end()), w.redshifts.end());
    }
    if (!had || o.given("smooth-mpc")) {
        w.smooth_mpc = parse_list(o.smooth, "--smooth-mpc");
        if (w.smooth_mpc.empty()) w.smooth_mpc = {std::min(kSmoothMpc, std::round(w.box_mpc() / 51.2 * 1e4) / 1e4)};
    }
    if (o.given("grid")) w.grid = o.grid;
    else if (!had) w.grid = set_grid(w.particles);
    if (!had || o.given("pm-steps")) w.pm_steps = o.pm_steps;
    if (!had || o.given("pm-factor")) w.pm_factor = o.pm_factor;
    if (!had || o.no_velocity) w.velocity = !o.no_velocity;
    w.box = std::stod(fmt_g(w.box, 6));   // (the digits lamina twin writes for monofonIC, and so the snapshots')
    if (!(w.box > 0)) throw std::runtime_error("--box takes a size in Mpc/h");
    if (o.given("multistream")) w.streams_mpc = o.streams_mpc;
    else if (is_new && !(w.streams_mpc > 0) && w.particles > 24)      // (3 distances in fewer are over an eighth of the box)
        w.streams_mpc = std::stod(fmt_g(3 * w.box_mpc() / w.particles, 4));
    check_settings(w);
    check_against_set(set, w);
    check_against_partner(set, w);
    return w;
}

// the seeds: those the set has, then the partner's (its boxes that are done before the others) and new ones
std::vector<long> seeds_of(const Options& o, const Set& set) {
    std::vector<long> want = set.seeds;
    int boxes = o.boxes;
    for (double v : parse_list(o.seeds, "--seeds"))
        if (std::find(want.begin(), want.end(), long(v)) == want.end()) want.push_back(long(v));
    if (!o.seeds.empty() && !o.given("boxes")) boxes = int(want.size());
    if (set.partner) {
        if (set.is_new && o.seeds.empty() && !o.given("boxes")) boxes = int(set.partner->done ? set.partner->done : set.partner->seeds.size());
        for (long k : set.partner->seeds)
            if (int(want.size()) < boxes && std::find(want.begin(), want.end(), k) == want.end()) want.push_back(k);
    }
    if (!o.only_combine && !boxes && o.seeds.empty() && set.seeds.empty()) throw std::runtime_error("--boxes takes how many boxes the set is to have");
    for (long k = o.first_seed; int(want.size()) < boxes; ++k)
        if (std::find(want.begin(), want.end(), k) == want.end()) want.push_back(k);
    for (long v : want)
        if (v <= 0) throw std::runtime_error("seeds are whole numbers above 0");
    return want;
}

// the mesh: the first box's, which lamina twin chose for the memory it had
void choose_mesh(Set& set) {
    set.mesh = set.s.pm_factor * set.s.particles;
    for (long v : set.seeds)
        if (!set.mesh) set.mesh = set.box(v).mesh();
    if (!set.partner) return;
    const int with = set.partner->mesh();        // (other forces would pass for the other universe's)
    if (!set.mesh) set.mesh = with;
    else if (with && with != set.mesh)
        set.no_partner("the two sets differ in more than their universe: the forces of " + set.partner->folder.filename().string() + " are from a " +
                       std::to_string(with) + "^3 mesh, not " + std::to_string(set.mesh) + "^3");
}

// what lamina twin says to this universe, before anything is written
void ask_twin(const Set& set) {
    Programs p;
    p.lamina = self_exe_path(), p.pm_factor = set.mesh / set.s.particles;
    ChildSpec spec;
    spec.argv = set.box(set.seeds.front()).twin(p);
    spec.argv.push_back("--plan");
    spec.pipe_stdout = spec.stderr_to_stdout = true;
    Child c(spec);
    std::string line, last;
    while (c.read_line(line)) last = line;
    while (!last.empty() && last.back() == '\n') last.pop_back();
    if (c.wait() != 0) throw std::runtime_error(last.rfind("lamina twin: ", 0) == 0 ? last.substr(13) : last);
}

// the disk: what every box leaves, and what the largest moment of one box adds (the initial conditions as monofonIC writes
// them beside their smaller copy, or the snapshots with a restart file and the one it replaces, or one output's grids)
struct Needs {
    double left = 0, most = 0;                   // GB
    size_t todo = 0, both = 0;                   // boxes to do; with another set's to come
    times::Timing work;                          // one box, all of it
};

Needs needs_of(const Options& o, const Set& set) {
    Needs n;
    const Setup& s = set.s;
    const double n3 = std::pow(double(s.particles), 3), cells = std::pow(double(s.grid), 3), nz = double(s.redshifts.size());
    const double snap = pm_snapshot_bytes(true) * n3 / 1e9, grids = 4e-9 * cells * (s.velocity ? 5 : 2);
    n.left = set.keep == "tables" ? 0. : nz * snap + (set.keep == "snapshots" ? 0. : nz * grids) + (set.keep == "all" ? snap : 0.);
    n.most = std::max({28e-9 * n3 + snap, snap + nz * snap + (o.restart_minutes == 0. ? 0. : 48e-9 * n3),
                       snap + nz * snap + (set.keep == "grids" || set.keep == "all" ? nz : 1.) * grids * 1.1});
    n.todo = set.seeds.size() - set.done(), n.both = n.todo + size_t(o.and_boxes);
    n.work.kind = "box", n.work.engine = "CPU", n.work.particles = n3, n.work.cells = cells;
    n.work.like = std::to_string(s.redshifts.size()) + " redshifts, " + std::to_string(s.smooth_mpc.size()) + " smoothings" + (s.velocity ? ", velocities" : "");
    return n;
}

double free_gb(const fs::path& root) {
    const double b = disk_free_bytes(nearest_folder(root.string()));
    return b > 0. ? b / 1e9 : 1e30;
}

std::string g3(double v) { return fmt_g(v, 3); }

void say_universe(const Set& set) {
    const Setup& s = set.s;
    if (!set.partner) return say("  universe: " + s.model.words());
    const Partner& partner = *set.partner;
    const std::string name = partner.folder.filename().string();
    std::string z;
    for (const Match& m : matches(s, partner.s))
        z += (z.empty() ? "" : ", ") + ("its z = " + fixed(partner.s.redshifts[m.with], 2) + " with z = " + fixed(s.redshifts[m.of], 2) + " here (the same " + m.what + ")");
    say("  universe: " + (s.model.usual() ? s.model.words(partner.s.model) : s.model.words()) + "; compared with " + name + " (" +
        std::to_string(partner.done) + " boxes done): " + z);
    if (!(s.streams_mpc > 0)) return;
    if (!(partner.s.streams_mpc > 0))
        say("  multi-stream volume: not counted in " + name + ", so the cells that a fold reaches are compared (a --boxes " + std::to_string(partner.seeds.size()) +
            " --multistream " + fmt_g(s.streams_mpc, 4) + " for that set adds it: its boxes are made again)");
    else if (!same_streams(s, partner.s))
        say("  multi-stream volume: counted from particles " + fmt_g(partner.s.streams_mpc, 4) + " Mpc apart in " + name + ", " + fmt_g(s.streams_mpc, 4) +
            " here, so the cells that a fold reaches are compared");
}

// what the set takes: the memory, the disk and the time
void say_plan(const Options& o, const Set& set, const Needs& n) {
    const Setup& s = set.s;
    const double n3 = std::pow(double(s.particles), 3);
    if (!o.plan) say(version_line());
    say("lamina box-set: " + std::to_string(set.seeds.size()) + (set.seeds.size() == 1 ? " box of " : " boxes of ") + fmt_g(s.box, 6) + " Mpc/h (" + fmt_g(s.box_mpc(), 4) + " Mpc), " +
        std::to_string(s.particles) + "^3 particles each, together the volume of one " +
        fmt_g(s.box_mpc() * std::cbrt(double(set.seeds.size())), 4) + " Mpc box; " + std::to_string(n.todo) + " to do");
    if (!s.model.usual() || set.partner) say_universe(set);
    const double ram = physical_memory_bytes() / gb::kMemory;
    const int cells_pm = pm_mesh_size(set.mesh > 0 ? double(set.mesh) / s.particles : pm_mesh_factor(s.particles, ram), s.particles);
    // the largest of a box's three steps: its initial conditions, its run and its grids (ps_lattice_plan.h's least)
    const double start = monofonic_memory_gb(n3), solver = pm_memory_gb(n3, cells_pm, o.threads > 0 ? o.threads : usable_threads()), cut = (24.2 * n3 + 1e9) / gb::kMemory;
    const double needed = std::max({start, solver, cut});
    say(plan_lines::memory(needed, ram));
    say("  disk: " + (n.left > 0 ? g3(n.left * double(n.both)) + " GB in all, " + g3(n.left) + " GB a box (" + g3(n.most) + " GB while one runs)"
                              : g3(n.most) + " GB while a box runs, then only its tables"));
    if (const auto t = times::expect(n.work); t && n.both) {
        auto all = *t;
        all.seconds *= double(n.both);
        say("  time: " + (n.both > 1 ? times::about(*t) + " a box, " + times::duration(all.seconds) + " in all" : times::about(all)));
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
    if (const double f = free_gb(set.root); f - o.min_free < n.left * double(n.both > 0 ? n.both - 1 : 0) + (n.both ? n.most : 0)) {
        const double room_for = f - o.min_free - n.most;
        const long room = std::max(0L, n.left > 0 ? long(room_for / n.left) + (f - o.min_free >= n.most) : f - o.min_free >= n.most ? long(n.both) : 0L);
        say("  WARNING: " + (room ? "room for " + std::to_string(room) + " more " + (room == 1 ? "box" : "boxes") : std::string("no room for another box")) + " (" + g3(f) +
            " GB free, " + g3(o.min_free) + " GB kept free)");
    }
}

Programs programs_of(const Options& o, bool boxes_to_do) {
    Programs p;
    p.lamina = self_exe_path();
    const std::string ps_at = fs::absolute(o.ps.empty() ? fs::path(p.lamina).parent_path() / "PS-DTFE" : fs::path(o.ps)).generic_string();
    p.ps = which(ps_at);   // (Windows: PS-DTFE.exe)
    p.monofonic = o.monofonic, p.threads = o.threads, p.restart_minutes = o.restart_minutes;
    if (boxes_to_do && p.ps.empty()) throw std::runtime_error("no PS-DTFE program at " + ps_at + " (make PS-DTFE, or --ps-dtfe PATH)");
    return p;
}

void write_settings(const Set& set) {
    json::object js = set.s.to_json();
    js["seeds"] = json::array(set.seeds.begin(), set.seeds.end());
    js["keep"] = set.keep;
    if (!set.pair.empty()) {                   // (as seen from this folder where the two share a disk's folder: they can move together)
        const fs::path to = fs::weakly_canonical(set.pair), at = to.lexically_relative(set.real);
        js["pair"] = at.empty() || std::count(at.begin(), at.end(), "..") > 2 ? to.generic_string() : at.generic_string();
    }
    if (!set.old || *set.old != json::value(js)) write_text(set.file, py_json_dumps(js, 2) + "\n");
}

// the boxes that are not done, one after the other, and all of them combined after each
void make_boxes(const Options& o, Set& set, Needs& n, bool fresh) {
    fs::create_directories(set.root);
    const runs::FolderHold hold(set.root.string(), "lamina box-set");
    Programs p = programs_of(o, n.todo > 0);
    write_settings(set);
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
            if (Box(set.root, set.seeds.front(), set.s).undo()) fs::remove(set.file, ec);
        };
    size_t k = 0;
    bool combined = false;
    for (long seed : set.seeds) {
        Box b = set.box(seed);
        ++k;
        if (!b.done()) {
            const double needs = std::max(0., n.most - b.on_disk_gb());   // (a stopped box has part of it already)
            if (const double f = free_gb(set.root); f - needs < o.min_free)
                throw std::runtime_error("only " + g3(f) + " GB is free: box " + std::to_string(k) + " needs " + g3(needs) + " GB, and " + g3(o.min_free) +
                                         " GB is kept free; the finished boxes are combined");
            say("lamina box-set: box " + std::to_string(k) + " of " + std::to_string(set.seeds.size()) + " (seed " + std::to_string(seed) + ")");
            p.pm_factor = set.mesh / set.s.particles;
            const bool whole = !(b.on_disk_gb() > 0);          // (no part of it from a run that stopped)
            const auto t0 = std::chrono::steady_clock::now();
            b.make(p, set.keep);
            if (whole) {
                n.work.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                n.work.peak_gb = times::own_peak_gb(true);
                times::record(n.work);
            }
            unbind.undo = nullptr;
            if (!set.mesh) set.mesh = b.mesh();
            set.combine_all();   // (after every box: the set so far can be looked at)
            combined = true;
        } else if (o.given("keep")) {
            b.clean(set.keep);   // (a smaller --keep than last time, said now: the files go)
        }
    }
    if (!combined) set.combine_all();
    say("lamina box-set: done; the combined tables are in " + (set.root / "combined").string() + (set.partner ? ", the comparison in " + (set.root / "pairs").string() : std::string()) +
        peak_memory());
}

void run_set(const Options& o) {
    Set set;
    set.root = fs::absolute(o.folder), set.file = set.root / "set.json", set.real = fs::weakly_canonical(set.root);
    set.keep = o.keep, set.pair = o.pair;
    if (std::find(kKeep.begin(), kKeep.end(), o.keep) == kKeep.end())
        throw std::runtime_error("--keep takes tables, snapshots, grids or all");
    if (o.and_boxes < 0 || (o.and_boxes && !o.plan)) throw std::runtime_error("--and-boxes takes a number of boxes, with --plan");
    if (o.given("restart-minutes") && !(o.restart_minutes >= 0.)) throw std::runtime_error("--restart-minutes takes 0 or more");
    read_set(o, set);
    set.must_pair = set.is_new || o.given("pair");
    if (!set.pair.empty()) find_partner(set);
    set.s = settings_of(o, set);
    bool fresh = set.is_new;                     // nothing of the set is there yet
    set.seeds = seeds_of(o, set);
    allow_open_files(2 * set.seeds.size() + 128);
    if (o.threads > 0) setenv("OMP_NUM_THREADS", std::to_string(o.threads).c_str(), 1);   // (PS-DTFE's)
    choose_mesh(set);
    for (long v : set.seeds) set.box(v).check(set.mesh), fresh = fresh && set.box(v).files().empty();
    if (o.only_combine) {
        if (set.with_voids().empty()) throw std::runtime_error("no box of the set is done yet");
        return set.combine_all();
    }
    if (set.is_new && !set.s.model.usual()) ask_twin(set);
    Needs needs = needs_of(o, set);
    say_plan(o, set, needs);
    if (!o.plan) make_boxes(o, set, needs, fresh);
}

}  // namespace

int run_box_set(int argc, char** argv) {
    Options o;
    const po::options_description opts = options_of(o);
    po::options_description hidden;
    hidden.add_options()("path", po::value(&o.folder));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    if (!cli_parse("box-set", argc, argv, all, pos, o.vm)) return 2;
    if (o.given("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    verbose_output() = verbose_output() || o.given("verbose");
    setenv("LAMINA_VERBOSE", "3", 1);   // (its programs': the logs of the boxes hold every line)
    if (o.folder.empty()) return say("lamina box-set: give the set's folder ('lamina box-set --help')"), 2;
    try {
        h5::quiet();
        run_set(o);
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
