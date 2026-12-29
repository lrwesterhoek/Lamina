// Which outputs of two cosmologies are at equal linear growth: see growth_match.h.
#include "growth_match.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <unordered_map>

#include "../base/expansion.h"
#include "explore_slice.h"
#include "explore_zoom.h"
#include "grid_reads.h"
#include "../base/h5util.h"
#include "../runs/run_layout.h"
#include "../base/util.h"

namespace lamina::explore {

namespace fs = std::filesystem;
namespace json = boost::json;

namespace {

struct Universe {                                     // a run, as its outputs' matches are judged by
    std::string folder, ics;
    json::object mark;                                // its dmo.json (empty: none)
    double box = 0;
    theory::Cosmo c;
    int64_t particles = 0;                            // in all
    std::vector<std::shared_ptr<const OutputSet>> outs;
    double growth(const OutputSet& o) const { return growth_d(1.0 / (1.0 + *o.redshift), c.omega_m, c.omega_l, c.de); }
};

std::string run_folder(const OutputSet& o) {
    return o.run && !o.run->folder.empty() ? o.run->folder : o.dir;
}

// what its marker file or its snapshot's header tells; nullopt: too little
std::optional<Universe> read_universe(const std::string& folder, const std::vector<std::shared_ptr<const OutputSet>>& outs) {
    Universe u;
    u.folder = folder, u.outs = outs, u.box = simulation_box(*outs.front());
    if (const auto v = read_json_file(dmo_settings(folder).string()); v && v->is_object()) u.mark = v->as_object();
    std::error_code ec;
    std::string snapshot;
    for (const auto& o : outs)
        if (const auto s = server_settings(*o)) {
            if (snapshot.empty()) snapshot = s->snapshot;
            if (u.ics.empty() && fs::is_regular_file(s->lagrangian_input, ec)) u.ics = s->lagrangian_input;
        }
    if (u.ics.empty()) u.ics = find_ics(folder);
    if (u.ics.empty() && fs::is_regular_file(folder + "/ics/ics.hdf5", ec)) u.ics = folder + "/ics/ics.hdf5";
    const theory::FoundCosmo found = cosmology(snapshot, folder);
    u.c = found.c;
    if (found.no_omega || std::fabs(u.c.omega_k()) > 1e-3) return std::nullopt;   // (lamina's runs and TNG are flat, or have nothing in place of the dark energy)
    if (const json::value* n = u.mark.if_contains("particles"); n && n->is_number()) u.particles = std::llround(std::pow(n->to_number<double>(), 3));
    else if (outs.front()->run && outs.front()->run->particles > 0) u.particles = std::llround(std::pow(double(outs.front()->run->particles), 3));
    else if (!snapshot.empty()) u.particles = std::llround(dark_particles(snapshot));
    return u;
}

bool same_cosmology(const Universe& a, const Universe& b) {
    const auto near = [](double x, double y) { return std::fabs(x - y) < 1e-4; };
    return near(a.c.omega_m, b.c.omega_m) && near(a.c.omega_l, b.c.omega_l) &&
           (a.c.omega_l == 0 || (near(a.c.de.w0, b.c.de.w0) && near(a.c.de.wa, b.c.de.wa)));
}

// the same box and particles from the same places, run by the same program (the places compared once, then remembered)
bool same_beginning(const Universe& a, const Universe& b, const std::atomic<bool>& stop) {
    if (!(a.particles > 0) || a.particles != b.particles || std::fabs(a.box - b.box) > 1e-4 * a.box) return false;
    if (a.mark.empty() != b.mark.empty()) return false;      // (one of them another program's)
    for (const char* k : {"code", "seed", "inverted", "lpt_order", "transfer", "zstart"}) {
        const json::value *x = a.mark.if_contains(k), *y = b.mark.if_contains(k);
        if (bool(x) != bool(y) || (x && *x != *y)) return false;
    }
    if (a.ics.empty() || b.ics.empty()) return !a.mark.empty();        // (as their dmo.json files say)
    std::error_code ec;
    const std::string other = fs::weakly_canonical(b.ics, ec).generic_string() + "|" + file_identity(b.ics).value_or("");
    try {
        const auto same = remembered_value(a.ics, "same-starts:" + other, [&]() -> std::optional<double> {
            const auto is = same_starts(a.ics, b.ics, a.box, stop);
            if (!is) throw std::runtime_error("not known");
            return *is ? 1.0 : 0.0;
        });
        return same ? *same > 0 : !a.mark.empty();
    } catch (const std::exception&) {
        return !a.mark.empty();
    }
}

}  // namespace

std::optional<bool> same_starts(const std::string& a, const std::string& b, double box, const std::atomic<bool>& stop) {
    std::error_code ec;
    if (fs::equivalent(a, b, ec)) return true;
    constexpr hsize_t kRows = 64;
    struct Sample {
        std::vector<int64_t> ids;
        std::vector<double> at;                       // in parts of the box
        double start = 1.0 / 128;                     // the scale factor
    };
    try {
        h5::quiet();
        h5::Id file[2] = {h5::open_file(a), h5::open_file(b)};
        std::array<double, 2> side{};
        Sample s[2];
        const h5::Id ids[2] = {h5::open_dataset(file[0], "PartType1/ParticleIDs"), h5::open_dataset(file[1], "PartType1/ParticleIDs")};
        const h5::Id xyz[2] = {h5::open_dataset(file[0], "PartType1/Coordinates"), h5::open_dataset(file[1], "PartType1/Coordinates")};
        for (int k = 0; k < 2; k++) {
            const h5::Id h = h5::open_group(file[k], "Header");
            side[size_t(k)] = h5::attr_doubles(h, "BoxSize").at(0);
            if (h5::has_attr(h, "Redshift")) s[k].start = 1.0 / (1.0 + h5::attr_doubles(h, "Redshift").at(0));
        }
        const hsize_t n = h5::shape_of(ids[0]).rows();
        if (n < kRows || h5::shape_of(ids[1]).rows() != n || !(side[0] > 0) || !(side[1] > 0)) return std::nullopt;
        std::vector<hsize_t> rows;
        for (hsize_t k = 0; k < kRows; k++) rows.push_back(hsize_t((double(k) + 0.5) / double(kRows) * double(n)));
        const auto read = [&](int k, const std::vector<hsize_t>& at) {
            s[k].ids.resize(at.size()), s[k].at.resize(3 * at.size());
            h5::read_row_list(ids[k], at, H5T_NATIVE_INT64, s[k].ids.data());
            h5::read_row_list(xyz[k], at, H5T_NATIVE_DOUBLE, s[k].at.data());
        };
        read(0, rows), read(1, rows);
        if (s[0].ids != s[1].ids) {                   // in another order: the rows of some of the one's particles in the other
            constexpr hsize_t kPart = 1 << 20;
            const hsize_t block = std::min<hsize_t>(1024, n / kRows), parts = (n + kPart - 1) / kPart;
            std::unordered_map<int64_t, hsize_t> want;
            std::vector<int64_t> some(block);
            for (const hsize_t r : rows) {
                const hsize_t at = std::min(r, n - block);
                h5::read_rows(ids[0], at, block, H5T_NATIVE_INT64, some.data());
                for (hsize_t i = 0; i < block; i++) want.emplace(some[i], at + i);
            }
            // (looked for here and there in the file until enough are found, in an eighth of a large one: all IDs of 2500^3
            // particles are 125 GB)
            const hsize_t most = std::min(parts, std::max<hsize_t>(64, parts / 8));
            hsize_t step = std::max<hsize_t>(1, hsize_t(0.618 * double(parts)));
            while (std::gcd(step, parts) != 1) step++;
            std::vector<hsize_t> here, there;
            for (hsize_t k = 0; k < most && here.size() < kRows; k++) {
                if (stop) return std::nullopt;
                const hsize_t at = k * step % parts * kPart;
                some.resize(size_t(std::min(kPart, n - at)));
                h5::read_rows(ids[1], at, some.size(), H5T_NATIVE_INT64, some.data());
                for (size_t i = 0; i < some.size() && here.size() < kRows; i++)
                    if (const auto it = want.find(some[i]); it != want.end()) here.push_back(it->second), there.push_back(at + i);
            }
            if (here.size() < kRows / 2) return false;             // (other particles)
            read(0, here), read(1, there);
        }
        double sum = 0;
        for (size_t i = 0; i < s[0].at.size(); i++) {
            const double d = s[1].at[i] / side[1] - s[0].at[i] / side[0];
            sum += std::pow((d - std::round(d)) * box, 2);
        }
        // (particles have moved some 8 Mpc x growth from the lattice, a few in a small box: other ones differ by as much)
        return std::sqrt(sum / double(s[0].at.size())) < 0.5 * s[0].start;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::map<std::string, GrowthMatch> growth_matches(const std::shared_ptr<const OutputSet>& o,
                                               const std::vector<std::shared_ptr<const OutputSet>>& all,
                                               const std::vector<std::string>& fields, const std::atomic<bool>& stop) {
    const auto has = [&fields](const OutputSet& x) {
        const auto names = x.field_names();
        return std::all_of(fields.begin(), fields.end(), [&names](const std::string& f) { return std::find(names.begin(), names.end(), f) != names.end(); });
    };
    std::map<std::string, std::vector<std::shared_ptr<const OutputSet>>> runs;
    for (const auto& x : all)
        if (x->dim == 3 && x->redshift && x->box && has(*x)) runs[run_folder(*x)].push_back(x);
    const auto own = runs.find(run_folder(*o));
    const std::optional<Universe> u = own == runs.end() ? std::nullopt : read_universe(own->first, own->second);
    std::vector<Universe> others;                     // those that began as it did
    for (const auto& [folder, outs] : runs) {
        if (stop || !u) break;
        // (a box of another size needs no file read)
        if (folder == own->first || std::fabs(simulation_box(*outs.front()) - u->box) > 1e-4 * u->box) continue;
        if (auto v = read_universe(folder, outs); v && !same_cosmology(*u, *v) && same_beginning(*u, *v, stop)) others.push_back(std::move(*v));
    }
    std::map<std::string, GrowthMatch> found;
    if (u)
        for (const auto& x : u->outs) {
            GrowthMatch best;
            bool type = false;
            for (const Universe& v : others) {
                for (const auto& y : v.outs) {
                    if (!std::all_of(fields.begin(), fields.end(), [&](const std::string& f) { return comparable_across(*x, *y, f); })) continue;
                    const double off = v.growth(*y) / u->growth(*x) - 1;
                    const bool same = y->type_label() == x->type_label();
                    // the nearest growth; of outputs as near, one made the same way
                    const double by = std::fabs(off) - std::fabs(best.off);
                    if (!best.out || by < -1e-6 || (by < 1e-6 && same && !type)) best = {y, off, ""}, type = same;
                }
            }
            if (!best.out) best.why = "needs another cosmology at equal growth";
            else if (std::fabs(best.off) > kEqualGrowth) best.out.reset(), best.why = "the nearest output's growth is " + fmt_g(100 * std::fabs(best.off), 2) + "% off";
            found[x->root] = best;
        }
    if (!found.count(o->root)) found[o->root] = {nullptr, 0, "needs another cosmology at equal growth"};
    return found;
}

}  // namespace lamina::explore
