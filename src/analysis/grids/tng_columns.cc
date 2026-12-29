#include "tng_columns.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "../base/h5util.h"
#include "../base/util.h"

namespace lamina {

namespace fs = std::filesystem;

namespace {

// the power of h in the units of TNG's files (https://www.tng-project.org/data/docs/specifications)
const std::map<std::string, double> kHPower = {{"Coordinates", -1.}, {"Masses", -1.}, {"Density", 2.}, {"MagneticField", 1.}, {"SubfindHsml", -1.}};

// the chunks of a folder by their numbers (without a snapshot: those of the only one there)
std::vector<std::string> chunks_in(const std::string& folder, std::string snap) {
    if (snap.empty()) {
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(folder, ec)) {
            const std::string name = e.path().filename().generic_string();
            const size_t dot = name.find('.');
            if (!starts_with(name, "snap_") || !ends_with(name, ".hdf5") || dot == std::string::npos) continue;
            const std::string here = name.substr(5, dot - 5);
            if (!snap.empty() && here != snap) throw std::runtime_error(folder + ": files of the snapshots " + std::min(snap, here) + " and " + std::max(snap, here));
            snap = here;
        }
    }
    std::vector<std::pair<long, std::string>> found;
    const std::string head = "snap_" + snap + ".", tail = ".hdf5";
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(folder, ec)) {
        const std::string name = e.path().filename().generic_string();
        if (name.size() <= head.size() + tail.size() || !starts_with(name, head) || !ends_with(name, tail)) continue;
        const std::string number = name.substr(head.size(), name.size() - head.size() - tail.size());
        if (number.size() > 6 || !std::all_of(number.begin(), number.end(), [](char c) { return c >= '0' && c <= '9'; })) continue;
        found.emplace_back(std::stol(number), e.path().generic_string());
    }
    std::sort(found.begin(), found.end());
    std::vector<std::string> out;
    for (auto& f : found) out.push_back(std::move(f.second));
    return out;
}

double header_number(hid_t header, const std::string& name, double otherwise) {
    return h5::has_attr(header, name) ? h5::attr_doubles(header, name).at(0) : otherwise;
}

}  // namespace

TngColumns::TngColumns(int type, const std::vector<std::string>& places, const std::string& snap, bool glance)
    : group_("PartType" + std::to_string(type)) {
    h5::quiet();                                              // (the notes say it)
    for (const std::string& p : places) look(p, snap, glance);
    const Place* first = find("Coordinates");
    if (!first) return;
    const Place at = *first;                                  // (the places move below)
    n_ = at.rows, a_ = at.a, box_ = at.box;
    std::vector<Place> same;
    for (Place& p : places_) {
        if (p.rows != n_) {
            notes_.push_back(p.name + ": " + std::to_string(p.rows) + " rows, not the " + std::to_string(n_) + " of " + at.name);
            continue;
        }
        if (std::fabs(p.a / at.a - 1.) > 1e-3) {
            notes_.push_back(p.name + ": at a = " + fmt_g(p.a, 4) + ", " + at.name + " is at " + fmt_g(at.a, 4));
            continue;
        }
        if (!glance) check_order(at, p);
        same.push_back(std::move(p));
    }
    places_ = std::move(same);
}

void TngColumns::look(const std::string& place, const std::string& snap, bool glance) {
    Place p;
    p.name = place;
    std::error_code ec;
    if (!fs::exists(place, ec)) {
        if (fs::is_symlink(fs::symlink_status(place, ec)))
            away_ = true, notes_.push_back(place + ": a link to " + fs::read_symlink(place, ec).generic_string() + ", which is not there");
        return;
    }
    const bool folder = fs::is_directory(place, ec);
    if (!folder && !fs::is_regular_file(place, ec)) return;
    if (folder && (fs::directory_iterator(place, ec), ec)) {
        away_ = true, notes_.push_back(place + ": " + ec.message());
        return;
    }
    std::string reading = place;
    try {
        const std::vector<std::string> files = folder ? chunks_in(place, snap) : std::vector<std::string>{place};
        bool any = false;
        double total = -1.;
        for (const std::string& path : files) {
            if (glance && path != files.front()) break;
            reading = path;
            const h5::Id f = h5::open_file(path), header = h5::open_group(f, "Header");
            if (path == files.front()) {
                const double want = header_number(header, "NumFilesPerSnapshot", double(files.size()));
                if (folder && want != double(files.size())) {
                    notes_.push_back(place + ": " + std::to_string(files.size()) + " of " + std::to_string(int64_t(want)) + " files");
                    return;
                }
                if (folder || want > 1.) {                    // (a merged file may keep the number of its chunks)
                    const size_t t = size_t(group_.back() - '0');
                    if (h5::has_attr(header, "NumPart_Total"))
                        if (const std::vector<double> low = h5::attr_doubles(header, "NumPart_Total"); t < low.size()) total = low[t];
                    if (total >= 0. && h5::has_attr(header, "NumPart_Total_HighWord"))
                        if (const std::vector<double> high = h5::attr_doubles(header, "NumPart_Total_HighWord"); t < high.size()) total += high[t] * 4294967296.;
                }
                p.h = h5::has_attr(header, "HFreeUnits") ? 1. : h5::snapshot_value(f, "HubbleParam").value_or(1.);
                if (!h5::has_attr(header, "Time") && !h5::has_attr(header, "Redshift")) throw std::runtime_error("no Time or Redshift in its header");
                p.a = header_number(header, "Time", 1. / (1. + header_number(header, "Redshift", 0.)));
                p.box = header_number(header, "BoxSize", 0.) / p.h / 1000.;
            }
            if (!h5::is_group(f, group_)) continue;           // (a chunk may have no gas at all)
            const h5::Id g = h5::open_group(f, group_);
            std::vector<std::string> here;
            int64_t rows = -1;
            for (const std::string& name : h5::members(g)) {
                if (!h5::is_dataset(g, name)) continue;
                const h5::Shape shape = h5::shape_of(h5::open_dataset(g, name));
                if (shape.scalar()) continue;
                if (rows < 0) rows = int64_t(shape.rows());
                if (rows != int64_t(shape.rows())) throw std::runtime_error("columns of different lengths");
                here.push_back(name);
            }
            if (rows <= 0) continue;
            p.files.push_back({path, p.rows, rows});
            p.rows += rows;
            if (!any) p.columns = here;
            else std::erase_if(p.columns, [&](const std::string& c) { return std::find(here.begin(), here.end(), c) == here.end(); });
            any = true;
        }
        if (!any) return;
        if (glance && folder && total >= 0.) p.rows = int64_t(total);
        if (total >= 0. && total != double(p.rows)) {
            notes_.push_back(place + ": " + std::to_string(p.rows) + " of " + std::to_string(int64_t(total)) + " rows");
            return;
        }
    } catch (const std::exception& e) {
        notes_.push_back(reading + ": " + e.what());          // (a file that is not whole)
        return;
    }
    places_.push_back(std::move(p));
}

const TngColumns::Place* TngColumns::find(const std::string& column) const {
    for (const Place& p : places_)
        if (std::find(p.columns.begin(), p.columns.end(), column) != p.columns.end()) return &p;
    return nullptr;
}

bool TngColumns::has(const std::string& column) const { return n_ > 0 && find(column) != nullptr; }
std::string TngColumns::place(const std::string& column) const {
    const Place* p = find(column);
    return p ? p->name : "";
}

std::vector<std::string> TngColumns::files(const std::string& column) const {
    std::vector<std::string> out;
    if (const Place* p = find(column))
        for (const File& f : p->files) out.push_back(f.path);
    return out;
}

bool TngColumns::uses(const std::string& place) const {
    return std::any_of(places_.begin(), places_.end(), [&](const Place& p) { return p.name == place; });
}

// Where both have IDs: some rows of the same particles
void TngColumns::check_order(const Place& a, const Place& b) {
    auto ids = [&](const Place& p, int64_t lo, int64_t n) {
        std::vector<uint64_t> id(static_cast<size_t>(n), 0);
        for (const File& f : p.files) {
            const int64_t from = std::max(lo, f.first), to = std::min(lo + n, f.first + f.rows);
            if (from >= to) continue;
            const h5::Id file = h5::open_file(f.path), d = h5::open_dataset(file, group_ + "/ParticleIDs");
            h5::read_rows(d, hsize_t(from - f.first), hsize_t(to - from), H5T_NATIVE_UINT64, id.data() + (from - lo));
        }
        return id;
    };
    auto with = [](const Place& p) { return std::find(p.columns.begin(), p.columns.end(), "ParticleIDs") != p.columns.end(); };
    if (a.name == b.name) return;
    if (!with(a) || !with(b)) {
        unchecked_.insert(b.name);
        return;
    }
    const int64_t n = std::min<int64_t>(4096, a.rows);
    for (int64_t k = 0; k < 8; k++) {
        const int64_t lo = (a.rows - n) * k / 7;
        if (ids(a, lo, n) != ids(b, lo, n)) throw std::runtime_error(b.name + ": its " + group_ + " is not in the order of " + a.name);
    }
}

void TngColumns::read(const std::string& column, int64_t lo, int64_t n, std::vector<double>& out) const {
    const Place* p = find(column);
    if (!p) throw std::runtime_error("no " + group_ + "/" + column);
    out.clear();
    size_t width = 0;
    for (const File& f : p->files) {
        const int64_t from = std::max(lo, f.first), to = std::min(lo + n, f.first + f.rows);
        if (from >= to) continue;
        const h5::Id file = h5::open_file(f.path), d = h5::open_dataset(file, group_ + "/" + column);
        const size_t w = size_t(h5::shape_of(d).row_elems());
        if (width == 0) width = w, out.resize(size_t(n) * w);
        if (w != width) throw std::runtime_error(f.path + ": " + column + " has another width than in the first chunk");
        h5::read_rows(d, hsize_t(from - f.first), hsize_t(to - from), H5T_NATIVE_DOUBLE, out.data() + size_t(from - lo) * w);
    }
    const auto power = kHPower.find(column);
    if (power == kHPower.end() || p->h == 1.) return;
    const double by = std::pow(p->h, power->second);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(out.size()); i++) out[size_t(i)] *= by;
}

const std::vector<TngField>& tng_fields() {
    static const std::vector<TngField> fields = {
        {"tng_potential", 1, {"Potential"}, true},
        {"tng_dispersion", 1, {"SubfindVelDisp"}, true},
        {"gas_density", 0, {"Masses"}},
        {"gas_temperature", 0, {"Masses", "InternalEnergy", "ElectronAbundance", "StarFormationRate"}},
        {"gas_metallicity", 0, {"Masses", "GFM_Metallicity"}},
        {"gas_magnetic", 0, {"Masses", "Density", "MagneticField"}, true},
    };
    return fields;
}

std::vector<std::string> tng_fields_of(const std::string& words) {
    std::string spaced = words, known;
    std::replace(spaced.begin(), spaced.end(), ',', ' ');
    std::istringstream in(spaced);
    std::set<std::string> asked{std::istream_iterator<std::string>(in), {}};
    const bool all = asked.erase("all") > 0;
    std::vector<std::string> out;
    for (const TngField& f : tng_fields()) {
        if (asked.erase(f.name) > 0 || all) out.push_back(f.name);
        known += std::string(f.name) + ", ";
    }
    if (!asked.empty()) throw std::runtime_error("unknown field '" + *asked.begin() + "' (one of " + known + "or all)");
    return out;
}

bool tng_full_snapshot(int64_t snapshot) {
    static const std::set<int64_t> full = {2, 3, 4, 6, 8, 11, 13, 17, 21, 25, 33, 40, 50, 59, 67, 72, 78, 84, 91, 99};
    return full.count(snapshot) > 0;
}

std::vector<TngField> tng_fields_for(bool dark, int64_t snapshot) {
    std::vector<TngField> out = tng_fields();
    std::erase_if(out, [&](const TngField& f) { return (dark && f.type == 0) || (f.full && !tng_full_snapshot(snapshot)); });
    return out;
}

std::string missing_column(const TngField& field, const TngColumns& columns) {
    if (columns.rows() == 0) return "Coordinates";
    for (const std::string& c : field.columns)
        if (!columns.has(c)) return c;
    return "";
}

std::vector<std::string> tng_column_places(const std::string& snapdir, const std::vector<std::string>& merged) {
    std::vector<std::string> out = merged;
    for (const std::string& p : {snapdir + "/columns", snapdir + "/gas", snapdir}) out.push_back(p);
    return out;
}

std::vector<std::string> tng_fields_in(const std::string& snapdir, const std::vector<std::string>& merged) {
    std::vector<std::string> out;
    const std::string folder = fs::path(snapdir).filename().generic_string(), head = "snapdir_";
    if (!starts_with(folder, head)) return out;
    const std::vector<std::string> places = tng_column_places(snapdir, merged);
    const TngColumns gas(0, places, folder.substr(head.size()), true), dm(1, places, folder.substr(head.size()), true);
    for (const TngField& f : tng_fields())
        if (missing_column(f, f.type == 0 ? gas : dm).empty()) out.push_back(f.name);
    return out;
}

}  // namespace lamina
