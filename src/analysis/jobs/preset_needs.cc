#include "preset_needs.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>

#include "../explore/caustic_skeleton.h"
#include "../explore/explore_server.h"
#include "../explore/explore_zoom.h"
#include "../grids/fieldset.h"
#include "../../gb_units.h"
#include "../runs/runlog.h"
#include "../base/util.h"
#include "../voids/void_tables.h"

namespace lamina::explore::needs {

namespace fs = std::filesystem;

namespace {

// another output of this one's run, whose voids can be followed once its particles are there
bool same_run(const OutputSet& o, const Output& x) {
    return o.redshift && o.box && !(o.sim.empty() && o.group.empty()) &&       // (files of one's own share a group, not a run)
           x && x->root != o.root && output_group(*x) == output_group(o) && x->prefix == o.prefix && x->dim == 3 && x->wraps() && x->box &&
           x->redshift && std::abs(x->length()[0] / o.length()[0] - 1) < 1e-5 && x->has("density");
}
bool has_particles(const OutputSet& o) { return tables::no_particles(o.file("density")->path).empty(); }

}  // namespace

std::string no_later(const Output& o, const std::vector<Output>& all) {
    if (!o || !o->redshift) return "needs the redshift";
    bool earlier = false, later = false;
    for (const Output& x : all) {
        if (!same_run(*o, x)) continue;
        if (later_than(*x, *o)) {
            if (has_particles(*x)) return "";
            later = true;
        } else if (later_than(*o, *x)) earlier = true;
    }
    return later ? "needs the later snapshot's particles" : earlier ? "last snapshot of the run, choose an earlier redshift"
                 : *o->redshift < 0.005 ? "needs a future snapshot of this run" : "needs a later snapshot of this run";
}

std::string look_run(const Output& o, const std::vector<Output>& all) {
    std::string there;
    for (const Output& x : all)
        if (o && same_run(*o, x) && has_particles(*x)) there += "|" + x->root;
    return there;
}

std::vector<Output> run_of(const Output& o, const std::vector<Output>& all) {
    std::vector<Output> run;
    if (!o) return run;
    std::set<std::string> moments{output_moment(*o)};
    for (const Output& x : all)
        if (same_run(*o, x) && has_particles(*x) && moments.insert(output_moment(*x)).second) run.push_back(x);
    std::stable_sort(run.begin(), run.end(), [](const Output& a, const Output& b) { return *a->redshift < *b->redshift; });
    run.insert(run.begin(), o);
    return run;
}

double keep_free(double bytes) { return std::min(kKeepFreeBytes, 20. * bytes); }

double cells_bytes(int64_t n) {
    const int64_t k = (n + tables::kCells - 1) / tables::kCells;                 // (basin_cells.h)
    return class_bytes(n % k ? tables::kCells : n / k, 8);
}

double class_bytes(int64_t n, int bytes) { return double(n) * double(n) * double(n) * bytes; }

double memory_bytes(const std::string& table, int64_t n, double box, double particles, size_t outputs) {
    const auto grid = [&](double sigma) { return tables::need_gb(n, sigma * double(n) / box) * gb::kMemory; };
    if (n <= 0 || !(box > 0)) return 0;
    if (table == "tree") return std::max(grid(tables::tree_smoothing(box)), grid(tables::inside_smoothing(box)));
    // (the positions now and at the start, and the lattice's; the positions of one snapshot after another)
    if (table == "fold_class") return 50. * particles + class_bytes(n, 4);
    if (table == kFates)
        return tables::need_gb(n, tables::fates_smoothing(box) * double(n) / box, outputs, std::llround(std::cbrt(particles))) * gb::kMemory;
    if (table == "skeleton") {
        skel::Inputs in;
        in.box = box, in.particles = int64_t(particles);
        return skel::need_bytes(in, skel::default_smoothing(in));
    }
    return 0;
}

namespace {
// '' when 'o' has a density on a whole periodic box, else what it lacks
std::string no_box(const OutputSet& o) {
    if (o.dim != 3) return "needs a 3D output";
    if (!o.wraps()) return "needs a whole periodic box";
    if (!o.box) return "needs the box's size";
    return o.has("density") ? "" : "needs the density";
}

// 'file' was written after each of these
bool newer(const std::string& file, const std::vector<std::string>& from) {
    const FileStamp f = file_stamp(file);
    return f.ok() && std::all_of(from.begin(), from.end(), [&](const std::string& p) { return file_stamp(p).mtime_ns <= f.mtime_ns; });
}
}  // namespace

Start start_of(const OutputSet& o, const Places& at) {
    Start s;
    const auto kw = server_settings(o, "", at.ics, at.roots);
    s.snapshot = kw ? kw->snapshot : o.snapshot_file().value_or("");
    if (s.snapshot.empty() || !file_stamp(s.snapshot).ok()) return s.why = "needs the snapshot", s;
    s.ics = kw && !kw->lagrangian_input.empty() ? kw->lagrangian_input : at.ics;
    if (s.ics.empty() && has_initial_coordinates(s.snapshot) != std::optional<bool>(true)) {
        s.ics = find_ics(fs::path(s.snapshot).parent_path().parent_path().generic_string(), at.roots);
        if (s.ics.empty()) s.why = "needs the initial conditions";
    }
    if (!s.ics.empty() && !file_stamp(s.ics).ok()) s.why = "needs the initial conditions";
    return s;
}

State state_of(const std::string& table, const Output& out, const std::vector<Output>& all, const Places& at) {
    State s;
    if (!out) return s.why = "no grids", s;
    const OutputSet& o = out->parent ? *out->parent : *out;
    if (s.why = no_box(o); !s.why.empty()) return s;
    const std::string density = o.file("density")->path;
    const double side = o.length()[0];
    double particles = 0;
    size_t outputs = 1;
    auto kept = [&](const std::string& file, double bytes) {
        s.files.push_back(file);
        if (!tables::kept(file)) s.todo.push_back(file), s.bytes += bytes;
    };
    if (table == "tree") {
        kept(tables::tree_file(density, tables::tree_smoothing(side), 0), kRowsBytes);
        kept(tables::tree_file(density, tables::inside_smoothing(side), tables::kCells), kRowsBytes + cells_bytes(o.n));
    } else if (table == kFates) {
        if (s.why = tables::no_particles(density); !s.why.empty()) return s;
        std::vector<std::string> densities;
        for (const Output& x : run_of(out->parent ? out->parent : out, all)) densities.push_back(x->file("density")->path);
        if (densities.size() < 2) return s.why = "needs another snapshot", s;
        kept(tables::fates_file(densities, tables::fates_smoothing(side), tables::kCells), kRowsBytes + cells_bytes(o.n));
        if (outputs = densities.size(); !s.todo.empty()) particles = dark_particles(o.snapshot_file().value_or(""));
    } else if (table == "skeleton") {
        const auto in = skel::inputs(o, at.ics, at.roots, &s.why);
        if (!in) return s;
        const double smoothing = skel::default_smoothing(*in);
        s.files = {skel::kept_file(*in, smoothing)};
        if (!skel::kept(*in, smoothing)) s.todo = s.files, s.bytes = kSkeletonBytes, particles = double(in->particles);
    } else if (table == "fold_class" || table == "nexus_class") {
        const bool fold = table == "fold_class";
        std::vector<std::string> from{density};
        if (fold) {
            if (!o.is_ps()) return s.why = "standard DTFE has no streams", s;
            const Start start = start_of(o, at);
            if (!start.why.empty()) return s.why = start.why, s;
            from = {start.snapshot};
            if (!start.ics.empty()) from.push_back(start.ics);
        }
        s.files = {o.root + (fold ? ".a_foldClass" : ".a_nexusClass")};
        // (o.has: of this grid's size)
        if (!o.has(table) || !newer(s.files[0], from)) {
            s.todo = s.files, s.bytes = class_bytes(o.n, fold ? 4 : o.bytes);
            if (fold) particles = dark_particles(from[0]);
        }
    } else {
        throw std::runtime_error("no table '" + table + "'");
    }
    if (const double memory = s.todo.empty() ? 0 : memory_bytes(table, o.n, side, particles, outputs); memory > physical_memory_bytes())
        s.why = "needs " + gb::memory(memory) + " of memory";
    return s;
}

std::vector<Missing> missing(const Output& out, const std::vector<std::string>& keys, const std::vector<Output>& all,
                             const Places& at) {
    std::vector<Missing> r;
    if (!out) return r;
    const OutputSet& o = out->parent ? *out->parent : *out;
    const auto fields = o.field_names();
    // the run's own settings, for a run again with one more field
    std::optional<runlog::RunRecord> run;
    auto again = [&](Missing& m) {
        if (!run) run = runlog::parse_runlog(o.root + ".runlog", o.sim, o.snap);
        m.job = "grids", m.seconds = run->shortened ? 0 : run->wall_seconds.value_or(0);
        m.why = run->command.empty() ? "its run left no log" : run->older() ? "made by an older version: run the grids again" : "";
    };
    for (const std::string& key : keys) {
        if (key == "voids") continue;
        Missing m;
        m.key = key == "caustic_class" ? "caustics" : key;
        m.label = label_of(m.key), m.word = m.key;
        const auto& t = tables();
        if (std::any_of(t.begin(), t.end(), [&](const Table& x) { return key == x.name; })) {
            const State s = state_of(key, out, all, at);
            if (s.why.empty() && s.todo.empty()) continue;
            m.job = "tables", m.why = s.why, m.bytes = s.bytes;
        } else if (key == "tessellation") {
            ServerInputs in;
            in.ic_roots = at.roots, in.ics = at.ics, in.folders = at.tessellations;
            const ServerPlan plan = server_plan(o, in);
            if (plan.ok() && tess_state(plan).ready) continue;
            if (const auto cost = plan.ok() ? server_cost(plan.kw->snapshot, plan.kw->phase_space) : std::nullopt)
                m.bytes = cache_need_gb(plan, *cost) * gb::kDisk;
            m.job = "tables", m.why = !plan.kw ? "needs the snapshot" : !plan.ok() ? "needs the initial conditions" : "";
        } else {
            const std::string field = m.key == "caustics" ? "caustic_class" : key;
            if (std::find(fields.begin(), fields.end(), field) != fields.end()) continue;
            const ExtraField* extra = extra_field(field);
            static const std::set<std::string> run_makes{"density", "velocity", "gradient", "divergence", "shear", "vorticity", "dispersion"};
            if (extra && o.has("velocity") && !(extra->density && !o.has("density"))) {
                m.job = "meanfield";
                for (const auto& [option, made] : extra_options())
                    if (std::find(made.begin(), made.end(), field) != made.end()) m.word = option;
            } else if (!o.is_ps() && (m.key == "caustics" || m.key == "streams" || m.key == "dispersion")) {
                m.why = "standard DTFE has none";
            } else if (m.key == "caustics" || run_makes.count(key)) {
                again(m);
                if (m.key != "caustics") m.word = key + "_a";
            } else {
                m.why = "not among these grids";
            }
            m.bytes = class_bytes(o.n, o.bytes) * std::max(1, o.ncomp(field));
        }
        if (std::none_of(r.begin(), r.end(), [&](const Missing& x) { return x.key == m.key; })) r.push_back(std::move(m));
    }
    return r;
}

}  // namespace lamina::explore::needs
