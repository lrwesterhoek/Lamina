// lamina stream-velocities: the velocity distribution of the dark matter at chosen points of an output, from the sheet
// itself: every stream there with its density, its velocity and where its matter started. Explore's click shows the same
// numbers for one point: both ask PS-DTFE's '--serve' (explore_server.h), on the same saved tessellation. One HDF5 table;
// plot_stream_velocities.py draws it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "../base/cli.h"
#include "../explore/explore_data.h"
#include "../explore/explore_server.h"
#include "../explore/explore_zoom.h"
#include "../base/h5util.h"
#include "../base/proc.h"
#include "../grids/query_client.h"
#include "../base/table_io.h"
#include "tools.h"
#include "../base/util.h"

namespace lamina {

namespace {

namespace fs = std::filesystem;
namespace ex = explore;

// 'x y z' a line; '#' starts a comment
std::vector<double> read_points(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<double> p;
    std::string line;
    for (int k = 1; std::getline(f, line); k++) {
        line = line.substr(0, line.find('#'));
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream s(line);
        double x[3];
        std::string more;
        if (!(s >> more)) continue;
        std::istringstream t(line);
        if (!(t >> x[0] >> x[1] >> x[2]) || (t >> more))
            throw std::runtime_error(path + ", line " + std::to_string(k) + ": give x y z");
        p.insert(p.end(), x, x + 3);
    }
    return p;
}

std::string cell(const char* form, double v) {
    char b[64];
    std::snprintf(b, sizeof b, form, v);
    return b;
}

// A periodic box folds a point outside it back in without a word: that is a point in other units than Mpc, so say so
void require_inside(const std::vector<double>& at, const ex::ServerSettings& kw) {
    if (!kw.periodic || std::find(kw.options.begin(), kw.options.end(), "--box") != kw.options.end()) return;
    double box = 0.;
    try {
        h5::quiet();
        const auto side = h5::attr_doubles(h5::open_group(h5::open_file(kw.snapshot), "Header"), "BoxSize");
        box = side.at(0) / kw.mpc_unit.value_or(1000.);
    } catch (const std::exception&) {
        return;                              // (no HDF5 header: nothing to hold them against)
    }
    for (size_t i = 0; i < at.size(); i++)
        if (!(at[i] >= 0. && at[i] <= box * (1. + 1e-9)))
            throw std::runtime_error("the point (" + fmt_g(at[i / 3 * 3]) + ", " + fmt_g(at[i / 3 * 3 + 1]) + ", " + fmt_g(at[i / 3 * 3 + 2]) +
                                     ") lies outside the box of " + fmt_g(box, 4) + " Mpc");
}

}  // namespace

int run_stream_velocities(int argc, char** argv) {
    std::string root, points, table, snapshot, ics, cache;
    std::vector<double> at;
    int rows = 12;
    po::options_description opts(
        "lamina stream-velocities <output> --at X Y Z [--at X Y Z ...] [--points FILE] [-o table.h5]\n\n"
        "Every stream of a PS-DTFE output at the points given (Mpc): its density / rho_bar, its velocity in km/s and where its "
        "matter started, the densest first; and for each point the streams' mean velocity and dispersion, by mass. The "
        "tessellation is the one Explore uses, built the first time. <output> is the grids' path before '.a_den'.\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("at", po::value(&at)->multitoken()->composing(), "a point, in Mpc; may be given more than once")
        ("points", po::value(&points), "a file with more points, 'x y z' on each line")
        ("output,o", po::value(&table), "the table (HDF5) to write")
        ("rows", po::value(&rows), "streams to print for each point (default 12; 0: none)")
        ("snapshot", po::value(&snapshot), "the snapshot, where the output's own is not found")
        ("ics", po::value(&ics), "its initial positions, likewise")
        ("cache", po::value(&cache), "the folder of the saved tessellation (default: Explore's)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&root));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("stream-velocities", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help")) {
        std::cout << opts << std::endl;
        return 0;
    }
    if (root.empty() || (at.empty() && points.empty()) || at.size() % 3 != 0 || rows < 0) {
        std::cerr << "lamina stream-velocities: error: give an output and its points: --at X Y Z or --points FILE" << std::endl;
        return 2;
    }
    try {
        if (!points.empty()) {
            const std::vector<double> more = read_points(points);
            at.insert(at.end(), more.begin(), more.end());
        }
        if (at.empty()) throw std::runtime_error("no points in " + points);
        for (const std::string sfx : {".a_den", ".den", "."})
            if (root.size() > sfx.size() && root.compare(root.size() - sfx.size(), std::string::npos, sfx) == 0) {
                root.resize(root.size() - sfx.size());
                break;
            }
        root = fs::absolute(root).lexically_normal().generic_string();
        const auto o = ex::opened_output(root);
        if (!o || !*o) throw std::runtime_error("no grids at '" + root + "'");
        if (o->dim != 3 || o->estimator_label() != "PS-DTFE") throw std::runtime_error("'" + root + "' is no 3D PS-DTFE output");
        ex::ServerInputs in;
        const std::string self = self_exe_path();
        in.repo = self.empty() ? "." : fs::path(self).parent_path().generic_string();
        in.snapshot = snapshot, in.ics = ics, in.cache_dir = cache;
        in.ic_roots = ex::ic_search_roots("");
        const ex::ServerPlan plan = ex::server_plan(*o, in);
        if (!plan.kw) throw std::runtime_error("no snapshot known for this output: give --snapshot (and --ics)");
        if (!plan.ok()) throw std::runtime_error(plan.problem);
        require_inside(at, *plan.kw);
        fs::create_directories(plan.cache_dir);
        std::cerr << "loading the tessellation of " << plan.kw->snapshot << std::endl;
        QueryServer server(plan.opts);
        const PointFields f = server.evaluate(at);
        const size_t n = size_t(f.n);
        std::vector<double> mean(3 * n), sigma(n);
        std::vector<int64_t> count(n), offsets(f.offsets.begin(), f.offsets.end());
        for (size_t i = 0; i < n; i++) {
            if (!ex::mass_velocity(f, i, 3, &mean[3 * i]))
                for (size_t d = 0; d < 3; d++) mean[3 * i + d] = f.streams[i] > 0 ? f.velocity[3 * i + d] : std::nan("");
            const double tr = f.dispersion[6 * i] + f.dispersion[6 * i + 3] + f.dispersion[6 * i + 5];
            sigma[i] = std::sqrt(std::max(tr, 0.0));
            count[i] = f.streams[i];
            std::cout << "(" << fmt_g(at[3 * i]) << ", " << fmt_g(at[3 * i + 1]) << ", " << fmt_g(at[3 * i + 2]) << ") Mpc: " << count[i]
                      << (count[i] == 1 ? " stream" : " streams") << ", density " << fmt_g(f.density[i], 4) << ", mean velocity ("
                      << cell("%.1f", mean[3 * i]) << ", " << cell("%.1f", mean[3 * i + 1]) << ", " << cell("%.1f", mean[3 * i + 2])
                      << ") km/s, dispersion " << cell("%.1f", sigma[i]) << " km/s\n";
            const size_t a = size_t(offsets[i]), b = size_t(offsets[i + 1]), show = std::min(b, a + size_t(rows));
            if (show > a) std::cout << "      density        vx        vy        vz   km/s     started at (Mpc)\n";
            for (size_t s = a; s < show; s++) {
                char line[160];
                const double *v = &f.stream_velocity[3 * s], *q = f.has_lagrangian ? &f.stream_lagrangian[3 * s] : nullptr;
                std::snprintf(line, sizeof line, "%13.5g %9.1f %9.1f %9.1f", f.stream_density[s], v[0], v[1], v[2]);
                std::cout << line;
                if (q) {
                    std::snprintf(line, sizeof line, "          %.3f %.3f %.3f", q[0], q[1], q[2]);
                    std::cout << line;
                }
                std::cout << "\n";
            }
            if (b > show && rows > 0) std::cout << "      and " << b - show << " more\n";
        }
        std::cout << std::flush;
        if (!table.empty()) {
            TableWriter w(table);
            const hsize_t N = n, M = f.stream_density.size();
            w.f64("points", at, {N, 3});
            w.i64("streams", count);
            w.f64("density", f.density);
            w.f64("velocity", mean, {N, 3});
            w.f64("dispersion", f.dispersion, {N, 6});
            w.i64("offsets", offsets);
            w.f64("stream_density", f.stream_density);
            w.f64("stream_velocity", f.stream_velocity, {M, 3});
            if (f.has_lagrangian) w.f64("stream_start", f.stream_lagrangian, {M, 3});
            w.attr("output", root);
            w.attr("snapshot", plan.kw->snapshot);
            if (o->redshift) w.attr("redshift", *o->redshift);
            w.attr("units", "points and starts Mpc, densities / the mean density, velocities km/s (peculiar); point i has the streams "
                            "offsets[i] to offsets[i+1], the densest first; velocity and dispersion (xx xy xz yy yz zz) by mass");
            w.close();
            std::cerr << "-> " << table << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "lamina stream-velocities: error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace lamina
