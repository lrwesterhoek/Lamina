#include "halocat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>

#include <hdf5.h>

#include "fieldset.h"
#include "groupcat.h"
#include "h5util.h"
#include "sublink.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

std::string nnn(int64_t snap) {
    char b[32];
    std::snprintf(b, sizeof b, "%03lld", (long long)snap);
    return b;
}

// One catalogue column over the files, as groupcat.load concatenates it (a file without it adds no rows), in raw TNG
// units (a merged file's divided_by_h restored), as float64.
struct CatValues {
    std::vector<double> v;
    int64_t width = 1, rows = 0;
};

CatValues read_column(const std::vector<std::string>& files, const std::string& path) {
    CatValues c;
    bool found = false;
    for (const std::string& file : files) {
        const h5::Id f = h5::open_file(file);
        if (!h5::exists(f, path) || !h5::is_dataset(f, path)) continue;
        const h5::Id d = h5::open_dataset(f, path);
        const h5::Shape s = h5::shape_of(d);
        const int64_t rows = int64_t(s.rows()), w = int64_t(s.row_elems());
        if (found && w != c.width) throw std::runtime_error(file + ": " + path + " has another width than in the first file");
        c.width = w;
        found = true;
        const size_t at = c.v.size();
        c.v.resize(at + size_t(rows * w));
        if (rows) h5::read_rows(d, 0, hsize_t(rows), H5T_NATIVE_DOUBLE, c.v.data() + at);
        if (h5::has_attr(d, "divided_by_h")) {
            const double k = h5::attr_doubles(d, "divided_by_h").at(0);
            for (size_t i = at; i < c.v.size(); i++) c.v[i] *= k;
        }
        c.rows += rows;
    }
    if (!found) throw std::runtime_error("no " + path + " in the group catalogue (" + files.front() + ")");
    return c;
}

// rows of a catalogue group ('Group' or 'Subhalo') over the files, 0 when none has it
int64_t catalogue_rows(const std::vector<std::string>& files, const std::string& group, const std::string& probe) {
    int64_t n = 0;
    for (const std::string& file : files) {
        const h5::Id f = h5::open_file(file);
        const std::string path = group + "/" + probe;
        if (h5::exists(f, path) && h5::is_dataset(f, path)) n += int64_t(h5::shape_of(h5::open_dataset(f, path)).rows());
    }
    return n;
}

// the Hubble parameter of a snapshot: its catalogue header, else its combined snapshot's, else a raw chunk's
double hubble_of(const fs::path& root, int64_t snap) {
    try {
        return groupcat_header(root, snap).hubble;
    } catch (const std::exception&) {
    }
    const fs::path snapdir = root / ("snapdir_" + nnn(snap));
    const std::string combined = first_combined_in(snapdir.generic_string());
    if (!combined.empty()) return read_snapshot_meta(combined).hubble_h;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(snapdir, ec)) {
        const std::string n = e.path().filename().generic_string();
        if (n.rfind("snap_" + nnn(snap) + ".", 0) == 0 && e.path().extension() == ".hdf5") {
            const h5::Id f = h5::open_file(e.path().generic_string());
            return h5::attr_doubles(h5::open_group(f, "Header"), "HubbleParam").at(0);
        }
    }
    throw std::runtime_error("no header of snapshot " + nnn(snap) + " to read the Hubble parameter from (" +
                             snapdir.generic_string() + ")");
}

double wrap_mpc(double x, double box) {
    double w = std::fmod(x, box);
    if (w < 0) w += box;
    return w >= box ? 0.0 : w;
}

// the mass column of a kind's mass definition (group catalogue and tree names are the same)
std::string mass_column(const std::string& kind, const std::string& mass) {
    if (mass == "m200c") return "Group_M_Crit200";
    if (mass == "m200m") return "Group_M_Mean200";
    if (mass == "fof") return "GroupMass";
    (void)kind;
    return "SubhaloMass";
}

}  // namespace

std::string default_mass_of(const std::string& kind) { return kind == "groups" ? "m200c" : "subhalo"; }

std::string halo_request_problem(const HaloRequest& r) {
    if (r.source != "auto" && r.source != "catalogue" && r.source != "trees")
        return "the halo source must be auto, catalogue or trees";
    if (r.kind != "groups" && r.kind != "centrals" && r.kind != "subhalos")
        return "the halos must be groups, centrals or subhalos";
    const std::string m = r.mass.empty() ? default_mass_of(r.kind) : r.mass;
    if (m != "m200c" && m != "m200m" && m != "fof" && m != "subhalo")
        return "the halo mass must be m200c, m200m, fof or subhalo";
    if (r.kind == "groups" && m == "subhalo") return "groups have no subhalo mass: give m200c, m200m or fof";
    if (r.kind == "subhalos" && m != "subhalo")
        return "all subhalos have only their own mass (satellites have no group mass of their own): give subhalo";
    return "";
}

HaloSet read_halos(const fs::path& root, int64_t snap, const HaloRequest& r) {
    const std::string problem = halo_request_problem(r);
    if (!problem.empty()) throw std::runtime_error(problem);
    HaloSet hs;
    hs.kind = r.kind;
    hs.mass = r.mass.empty() ? default_mass_of(r.kind) : r.mass;
    hs.hubble = hubble_of(root, snap);
    const double h = hs.hubble;
    hs.box_mpc = box_ckpc_h(root, root / ("snapdir_" + nnn(snap)), snap) / h / 1000.0;
    const bool groups = r.kind == "groups";
    const std::vector<std::string> files = groupcat_files(root, snap);
    bool use_catalogue = r.source == "catalogue";
    if (r.source == "auto")
        use_catalogue = !files.empty() && catalogue_rows(files, groups ? "Group" : "Subhalo",
                                                         groups ? "GroupLen" : "SubhaloLen") > 0;
    if (use_catalogue && files.empty())
        throw std::runtime_error("no group catalogue of snapshot " + nnn(snap) + " in " +
                                 (root / ("groups_" + nnn(snap))).generic_string() + " (the trees have the halos: --halo-source trees)");
    const std::string mcol = mass_column(r.kind, hs.mass);
    const std::string rcol = hs.mass == "m200m" ? "Group_R_Mean200" : "Group_R_Crit200";
    // raw TNG units -> h-free Mpc and Msun
    const double to_mpc = 1.0 / h / 1000.0, to_msun = 1e10 / h;
    auto radius_of = [&](double ckpc_h) { return ckpc_h > 0 ? ckpc_h * to_mpc : std::nan(""); };
    std::vector<double> total_mass;          // FoF or subhalo mass of each row, for the particle mass
    if (use_catalogue) {
        hs.source = "catalogue";
        hs.origin = files.size() == 1 ? files[0] : (root / ("groups_" + nnn(snap))).generic_string();
        if (groups) {
            const CatValues pos = read_column(files, "Group/GroupPos"), len = read_column(files, "Group/GroupLen"),
                            fof = read_column(files, "Group/GroupMass");
            const CatValues m = mcol == "GroupMass" ? fof : read_column(files, "Group/" + mcol);
            CatValues first, rad;
            if (r.want_subfind) first = read_column(files, "Group/GroupFirstSub");
            if (r.want_radius) rad = read_column(files, "Group/" + rcol);
            for (int64_t g = 0; g < len.rows; g++) {
                hs.id.push_back(g);
                hs.pos_mpc.push_back({pos.v[size_t(3 * g)], pos.v[size_t(3 * g + 1)], pos.v[size_t(3 * g + 2)]});
                hs.mass_msun.push_back(m.v[size_t(g)] * to_msun);
                hs.n_particles.push_back(int64_t(len.v[size_t(g)]));
                total_mass.push_back(fof.v[size_t(g)]);
                if (r.want_subfind) hs.subfind.push_back(int64_t(first.v[size_t(g)]));
                if (r.want_radius) hs.r_mpc.push_back(radius_of(rad.v[size_t(g)]));
            }
        } else {
            const CatValues pos = read_column(files, "Subhalo/SubhaloPos"), len = read_column(files, "Subhalo/SubhaloLen"),
                            sm = read_column(files, "Subhalo/SubhaloMass"), grnr = read_column(files, "Subhalo/SubhaloGrNr");
            CatValues first, gm, rad;
            if (r.kind == "centrals" || r.want_radius) first = read_column(files, "Group/GroupFirstSub");
            const bool group_mass = mcol != "SubhaloMass";
            if (group_mass) gm = read_column(files, "Group/" + mcol);
            if (r.want_radius) rad = read_column(files, "Group/" + rcol);
            for (int64_t s = 0; s < len.rows; s++) {
                const int64_t g = int64_t(grnr.v[size_t(s)]);
                bool central = false;
                if (r.kind == "centrals" || r.want_radius) {
                    if (g < 0 || g >= first.rows) throw std::runtime_error("subhalo " + std::to_string(s) + "'s group " +
                                                                           std::to_string(g) + " is not in the catalogue");
                    central = int64_t(first.v[size_t(g)]) == s;
                    if (r.kind == "centrals" && !central) continue;
                }
                hs.id.push_back(s);
                hs.pos_mpc.push_back({pos.v[size_t(3 * s)], pos.v[size_t(3 * s + 1)], pos.v[size_t(3 * s + 2)]});
                hs.mass_msun.push_back((group_mass ? gm.v[size_t(g)] : sm.v[size_t(s)]) * to_msun);
                hs.n_particles.push_back(int64_t(len.v[size_t(s)]));
                total_mass.push_back(sm.v[size_t(s)]);
                if (r.want_subfind) hs.subfind.push_back(s);
                if (r.want_radius) hs.r_mpc.push_back(central ? radius_of(rad.v[size_t(g)]) : std::nan(""));
            }
        }
    } else {
        hs.source = "trees";
        const std::string dir = r.trees_dir.empty() ? SubLinkTrees::find_dir(root.generic_string()) : r.trees_dir;
        hs.origin = dir;
        const SubLinkTrees trees(dir);
        std::vector<std::string> names{"SubhaloID", "FirstSubhaloInFOFGroupID", "SubfindID", "SubhaloGrNr"};
        if (groups) {
            for (const char* c : {"GroupPos", "GroupLen", "GroupMass"}) names.push_back(c);
            if (mcol != "GroupMass") names.push_back(mcol);
        } else {
            for (const char* c : {"SubhaloPos", "SubhaloLen", "SubhaloMass"}) names.push_back(c);
            if (mcol != "SubhaloMass") names.push_back(mcol);
        }
        if (r.want_radius) names.push_back(rcol);
        const SubLinkTrees::SnapColumns t = trees.columns_at(snap, names);
        const auto& sid = t.v.at("SubhaloID");
        const auto& first = t.v.at("FirstSubhaloInFOFGroupID");
        const auto& pos = t.v.at(groups ? "GroupPos" : "SubhaloPos");
        const auto& len = t.v.at(groups ? "GroupLen" : "SubhaloLen");
        const auto& tot = t.v.at(groups ? "GroupMass" : "SubhaloMass");
        const auto& m = t.v.at(mcol);
        const auto& id = t.v.at(groups ? "SubhaloGrNr" : "SubfindID");
        std::vector<std::pair<int64_t, size_t>> order;      // groups: by group number, as the catalogue lists them
        for (int64_t i = 0; i < t.n; i++) {
            const bool central = sid[size_t(i)] == first[size_t(i)];
            if (r.kind != "subhalos" && !central) continue;
            order.emplace_back(groups ? int64_t(id[size_t(i)]) : int64_t(t.v.at("SubfindID")[size_t(i)]), size_t(i));
        }
        std::sort(order.begin(), order.end());
        const std::vector<double>* rad = r.want_radius ? &t.v.at(rcol) : nullptr;
        for (const auto& [key, i] : order) {
            hs.id.push_back(key);
            hs.pos_mpc.push_back({pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]});
            hs.mass_msun.push_back(m[i] * to_msun);
            hs.n_particles.push_back(int64_t(len[i]));
            total_mass.push_back(tot[i]);
            if (r.want_subfind) hs.subfind.push_back(int64_t(t.v.at("SubfindID")[i]));
            if (rad) hs.r_mpc.push_back(sid[i] == first[i] ? radius_of((*rad)[i]) : std::nan(""));
        }
        if (groups && !files.empty()) {
            const int64_t n_cat = catalogue_rows(files, "Group", "GroupLen");
            if (n_cat > 0) hs.n_groups_without_central = n_cat - int64_t(hs.id.size());
        }
    }
    for (auto& p : hs.pos_mpc)
        for (double& x : p) x = wrap_mpc(x * to_mpc, hs.box_mpc);
    double sum_m = 0;
    int64_t sum_n = 0;
    for (size_t i = 0; i < total_mass.size(); i++)
        if (hs.n_particles[i] > 0) {
            sum_m += total_mass[i];
            sum_n += hs.n_particles[i];
        }
    hs.particle_mass_msun = sum_n > 0 ? sum_m / double(sum_n) * to_msun : 0.0;
    return hs;
}

}  // namespace lamina
