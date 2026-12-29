#include "job_lists.h"

#include <algorithm>
#include <filesystem>

#include <QDir>

#include "../analysis/base/ascii.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/jobs/jobs_detail.h"
#include "../analysis/base/json_get.h"
#include "../analysis/runs/run_layout.h"
#include "../analysis/base/h5util.h"
#include "../analysis/base/util.h"
#include "widgets.h"

namespace lamina::app::lists {

using jobs::detail::join;
static std::string n3(int64_t n) { return jobs::detail::snap3(n); }

Sims sims(const std::string& root) {
    Sims out{jobs::simulations(root), {}};
    if (jobs::root_ok(root))
        for (const auto& s : jobs::tng_simulations())
            if (!jobs::detail::contains(out.names, s) && jobs::detail::is_dir(jobs::sim_dir(s, root))) out.begun.push_back(s);
    return out;
}

Snaps snaps(const std::string& sim, const std::string& root) {
    if (sim.empty()) return {};
    Snaps out;
    out.path = jobs::sim_dir(sim, root);
    out.there = jobs::detail::is_dir(out.path);
    out.snaps = jobs::snapshots(out.path, [](const std::string&) { return false; });
    return out;
}

Marks marks(const std::string& sim, const std::string& root, const std::function<jobs::OnDisk(const std::string&)>& of) {
    Marks out;
    const Snaps all = snaps(sim, root);
    for (const auto& s : all.snaps) out[s.n] = of(join(all.path, "snapdir_" + n3(s.n)));
    return out;
}

Slices slices(const std::string& sim, const std::string& root) {
    Slices out;
    if (!sim.empty())
        for (const auto& p : jobs::planes(jobs::sim_dir(sim, root))) out.emplace_back(p, jobs::detail::name_of(p) + "  (" + jobs::plane_shape(p) + ")");
    return out;
}

Data data(const std::string& sim, const std::string& root) {
    Data out;
    if (sim.empty() || !jobs::root_ok(root)) return out;
    out.root = true;
    out.path = jobs::sim_dir(sim, root);
    out.there = jobs::detail::is_dir(out.path);
    const bool tng = sim.rfind("TNG", 0) == 0;
    for (const int64_t n : jobs::data_snapshots(out.path)) {
        Data::Row r{n, jobs::snapshot_state(out.path, n), tng && jobs::all_tng_fields_there(out.path, sim, n), std::nullopt};
        const auto& ladder = jobs::snapshot_ladder();
        const bool known = tng && std::any_of(ladder.begin(), ladder.end(), [n](const auto& at) { return at.first == n; });
        if (r.state.merged && !known) r.z = h5::file_header_value(join(join(out.path, "snapdir_" + n3(n)), "combined_" + n3(n) + ".hdf5"), "Redshift");
        out.rows.push_back(std::move(r));
    }
    out.whole = jobs::sim_state(out.path);
    return out;
}

static int planes_of(const std::string& sidecar) {
    const auto side = read_json_file(sidecar);
    if (!side || !side->is_object()) return 0;
    return int(jget::num(side->as_object(), "planes"));
}

PlotChoices plot_choices(const std::string& sim, const std::string& root) {
    PlotChoices out;
    if (sim.empty()) return out;
    const std::string path = jobs::sim_dir(sim, root);
    for (const auto& sc : jobs::plane_sidecars(path)) {
        const std::string name = jobs::detail::name_of(sc), bin = sc.substr(0, sc.rfind('.')) + ".bin";
        out.slices.push_back({sc, name.substr(0, name.rfind('.')) + "  (" + jobs::plane_shape(bin) + ")", planes_of(sc)});
    }
    out.snaps = jobs::snapshots(path);
    out.prefixes = jobs::output_prefixes(path);
    return out;
}

std::vector<std::string> run_folders(const std::string& root, bool box_sets) {
    std::vector<std::string> out;
    if (!jobs::root_ok(root)) return out;
    auto take = [&](const QString& dir) {
        const std::string d = ss(dir);
        if (box_sets ? !QDir(dir + "/combined").entryList({"*.h5"}, QDir::Files).isEmpty() : runs::read_run(d)->marked) out.push_back(d);
    };
    const QDir top(qs(jobs::detail::expanded(root)));
    for (const QString& a : top.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
        take(top.filePath(a));
        const QDir in(top.filePath(a));
        for (const QString& b : in.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) take(in.filePath(b));
    }
    return out;
}

Cells cells(const jobs::PlotSpec& plots) {
    Cells out;
    if (plots.sim.empty() || !jobs::root_ok(plots.data_root)) return out;
    const std::string sp = plots.sim_path();
    out.fields = plots.map_fields();
    double box = runs::read_run(sp)->box;
    std::vector<std::string> dirs;
    for (const auto n : plots.snapshots) dirs.push_back(join(sp, "snapdir_" + n3(n)));
    for (const auto& s : jobs::snapshots(sp)) dirs.push_back(join(sp, "snapdir_" + n3(s.n)));
    for (const auto& d : dirs) {
        if (box <= 0)
            if (const auto b = h5::file_value(join(d, "combined_" + d.substr(d.size() - 3) + ".hdf5"), "BoxSize")) box = *b / 1000;
        for (const std::string& pre : {plots.prefix.empty() ? std::string("ps_output") : plots.prefix, std::string("output")}) {
            if ((pre == "output" && (plots.method == "ps" || !plots.prefix.empty())) || (pre == "ps_output" && plots.method == "dtfe")) continue;
            for (const char* ext : {".a_den", ".den"})
                if (const auto shape = explore::grid_shape(join(d, pre + ext), 1); shape && box > 0 && out.cell == 0) out.cell = box / double(shape->first);
        }
        if (out.cell > 0) break;
    }
    if (box > 0) out.cell_512 = box / 512;
    return out;
}

OwnTng tng_of(const std::string& f, const std::string& root) {
    namespace fs = std::filesystem;
    if (f.empty() || root.empty()) return std::nullopt;
    std::error_code ec;
    const fs::path file = fs::weakly_canonical(fs::path(jobs::detail::expanded(f)), ec);
    const std::string dir = file.parent_path().filename().generic_string();
    if (ec || dir.rfind("snapdir_", 0) != 0 || dir.size() <= 8 || !std::all_of(dir.begin() + 8, dir.end(), [](char c) { return c >= '0' && c <= '9'; }))
        return std::nullopt;
    for (const auto& sim : jobs::simulations(root)) {
        std::error_code e2;
        if (fs::weakly_canonical(fs::path(jobs::sim_dir(sim, root)), e2) == file.parent_path().parent_path() && !e2)
            return std::pair{sim, int64_t(std::stoll(dir.substr(8)))};
    }
    return std::nullopt;
}

OwnFile own_file(const std::string& file, const std::string& before, const std::string& root) {
    // pathlib's suffix: the part from the last dot of the name ('' for a name with none or a leading dot only)
    const std::string name = jobs::detail::name_of(file), path = jobs::detail::expanded(file);
    const size_t dot = name.rfind('.');
    const std::string suffix = ascii::lower(dot == std::string::npos || dot == 0 || dot + 1 == name.size() ? "" : name.substr(dot));
    OwnFile t{jobs::file_tells(path), {}, {}, jobs::own_files_places(root), jobs::own_files_folder(root), runs::grids_folder_of(path),
              before.empty() ? "" : runs::grids_folder_of(jobs::detail::expanded(before))};
    t.type = t.tells.input_type;
    if (!t.type && (suffix == ".hdf5" || suffix == ".h5" || suffix == ".hdf")) t.type = 105;
    else if (!t.type && (suffix == ".txt" || suffix == ".dat" || suffix == ".csv")) t.type = 111;
    t.dim = t.tells.dim ? t.tells.dim : t.type ? jobs::snapshot_dim(path, *t.type) : std::nullopt;
    return t;
}

std::string OwnFile::folder(const std::string& typed) const {
    const std::string out = jobs::detail::expanded(typed);
    const bool chosen = !typed.empty() && !jobs::detail::contains(places, out) && (run_before.empty() || out != run_before);
    return chosen ? typed : run.empty() ? mine : run;
}

void OwnFile::into(jobs::CustomSpec& c) const {
    if (type) c.input_type = *type;
    if (dim) c.dim_ = *dim;
    if (tells.initial_positions) c.lagrangian = *tells.initial_positions ? "file" : "separate";
    c.output_dir = folder(c.output_dir);
}

}  // namespace lamina::app::lists
