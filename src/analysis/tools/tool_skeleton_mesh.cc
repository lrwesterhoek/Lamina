// lamina skeleton-mesh: the caustic skeleton as surfaces and lines, from the initial conditions (caustic_skeleton.h). The 3D
// view's "Caustic skeleton" makes the same and keeps it in lamina's cache folder.
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

#include <omp.h>

#include "../explore/caustic_skeleton.h"
#include "../base/cli.h"
#include "../explore/explore_zoom.h"
#include "../grids/spectral.h"
#include "tools.h"
#include "../base/util.h"

namespace lamina {

int run_skeleton_mesh(int argc, char** argv) {
    std::string path, ics, out;
    double box = 0, smoothing = 0;
    int threads = 0;
    bool json = false;
    po::options_description opts(
        "lamina skeleton-mesh <output root | snapshot.hdf5> [options] -o skeleton.hdf5\n\n"
        "The walls and filaments of the caustic skeleton as triangles and line segments: found in the initial density, "
        "smoothed, and moved to the snapshot with its particles. The file holds Corners (fractions of the box), Normals, "
        "Lambda1, Triangles, Swallowtail and Umbilic (the filaments, two points a row).\n\nOptions");
    opts.add_options()("help,h", "this help")
        ("ics", po::value(&ics), "the initial conditions (default: the output's own)")
        ("box-mpc", po::value(&box), "the box side in Mpc (needed with a snapshot file, or where the output does not name it)")
        ("smoothing", po::value(&smoothing), "the Gaussian smoothing of the initial density, comoving Mpc (default: 3 in a box "
                                             "of 110 Mpc, with the square root of the box)")
        ("out,o", po::value(&out), "the HDF5 file to write")
        ("json", po::bool_switch(&json), "print the numbers as one line of JSON")
        ("threads", po::value(&threads), "threads (default: all cores)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::positional_options_description pos;
    pos.add("path", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("skeleton-mesh", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help") || path.empty()) {
        std::cout << opts << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    auto fail = [](const std::string& what, int code = 1) {
        std::cerr << "lamina skeleton-mesh: " << what << std::endl;
        return code;
    };
    if (out.empty()) return fail("give the file to write with -o", 2);
    if (threads > 0) omp_set_num_threads(threads);
    fftw_threads(omp_get_max_threads());
    namespace skel = explore::skel;
    try {
        std::string why;
        std::optional<skel::Inputs> in;
        if (ends_with(path, ".hdf5") || ends_with(path, ".h5")) {
            if (!(box > 0)) return fail("give the box side with --box-mpc", 2);
            in = skel::inputs_of(path, ics, box, &why);
        } else {
            std::shared_ptr<const explore::OutputSet> o;
            // (found in its folder, with its simulation's box; a root is the start of files' names, not a file)
            const auto given = std::filesystem::absolute(path).lexically_normal();
            const std::string dir = canonical_path(given.parent_path().generic_string());
            const std::string want = (std::filesystem::path(dir) / given.filename()).generic_string();
            for (const auto& [t, p] : explore::find_outputs("", {dir}))
                if (p->root == want) o = p;
            if (!o) o = explore::opened_output(want);
            if (!o || !*o) return fail("no grids at " + path);
            if (!o->box && !(box > 0)) return fail("give the box side with --box-mpc", 2);
            if (box > 0 && !o->box) {
                if (!o->snapshot_file()) return fail("no snapshot beside " + path + ": give the snapshot file");
                const std::string snap = *o->snapshot_file();
                if (ics.empty()) ics = explore::find_ics(std::filesystem::path(snap).parent_path().parent_path().generic_string());
                in = skel::inputs_of(snap, ics, box, &why, o->redshift);
            } else {
                in = skel::inputs(*o, ics, {}, &why);
            }
        }
        if (!in) return fail(why);
        if (!(smoothing > 0)) smoothing = skel::default_smoothing(*in);
        if (smoothing < 0.999 * skel::least_smoothing(*in))
            return fail("--smoothing is at least " + fmt_g(std::ceil(100 * skel::least_smoothing(*in)) / 100, 4) + " Mpc here", 2);
        const skel::Skeleton s = skel::compute(*in, smoothing);
        skel::write(s, *in, out);
        if (json)
            std::cout << py_json_dumps(json::object{{"smoothing", s.smoothing}, {"nodes", s.nodes}, {"growth", s.growth},
                                                    {"matched", s.matched}, {"follows", s.follows}, {"corners", int64_t(s.l1.size())},
                                                    {"triangles", s.triangles()}, {"swallowtail", int64_t(s.swallowtail.size() / 6)},
                                                    {"umbilic", int64_t(s.umbilic.size() / 6)}, {"file", out}}) << std::endl;
        else
            std::cout << "lamina skeleton-mesh: " << s.triangles() << " triangles, " << s.swallowtail.size() / 6 << " swallowtail and "
                      << s.umbilic.size() / 6 << " umbilic segments at " << fmt_g(s.smoothing, 4) << " Mpc -> " << out << std::endl;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    return 0;
}

}  // namespace lamina
