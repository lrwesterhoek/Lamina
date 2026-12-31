// lamina tng-fields: what TNG itself gives for each particle and gas cell, as grids beside an output's own.
//
// The gas ('.a_gasDen', '.a_gasTemp', '.a_gasMetal', '.a_gasB'): a gas cell of TNG is the Voronoi cell of its point, so the box is
// sampled at S^3 points in each cell of the grid and each sample belongs to the nearest gas cell. A gas cell's mass is shared
// equally among its samples; one without a sample is smaller than their spacing and goes into the grid cell it is in. So the
// mass is TNG's to the last cell, and a large cell of a void keeps its own shape. The temperature and the metallicity are
// averages by mass, the magnetic field the root of the mean square over the volume (the magnetic energy is TNG's to some percent,
// as each cell of the grid holds only about its own volume of samples).
//
// The potential and the velocity dispersion ('.a_tngPhi', '.a_tngVelDisp') are known at the dark matter particles: linear in the
// tetrahedra of their Delaunay tessellation, averaged exactly over each cell (std_sweep.h, as standard DTFE's velocity).
//
// Each grid's record, in the output's manifest (section "tng_fields"), names the files it came from (size, time) and the samples:
// a grid is kept while a run would make the same one.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <omp.h>

#include "../../CGAL_triangulation/std_sweep.h"
#include "../../field_table.h"
#include "../../gb_units.h"
#include "../../memory_budget.h"
#include "../../output_staging.h"
#include "../../posix_compat.h"
#include "../base/cli.h"
#include "../grids/grid_file.h"
#include "../grids/grid_input.h"
#include "../base/h5util.h"
#include "../runs/manifest.h"
#include "../grids/nearest_points.h"
#include "../grids/tng_columns.h"
#include "tools.h"
#include "../base/util.h"

// (thread_count.h: DTFE's partitioned runs count theirs here, the sweep alone has none)
std::atomic<int> dtfePartitionsInFlight{0}, dtfeTriangulationConcurrency{0}, dtfeTriangulationsRemaining{0};

namespace lamina {

namespace {

namespace po = boost::program_options;
namespace fs = std::filesystem;

void say(const std::string& s) { std::cerr << s << std::endl; }
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr int64_t kRows = int64_t(1) << 22;                  // read at a time
constexpr double kKept = 1e9;                                // bytes of memory and of disk left to the rest

// A new grid of an output, n^3 values in its precision; under its own name once it is whole
class NewGrid {
public:
    NewGrid(std::string field, const std::string& root, int64_t n, int bytes)
        : field_(std::move(field)), row_(*fieldtable::find(field_.c_str(), fieldtable::kAux)), n_(n), bytes_(size_t(bytes)),
          path_(root + ".a_" + row_.suffix), part_(outputStageUnfinished(path_)), file_(std::in_place, part_, true) {}
    NewGrid(const NewGrid&) = delete;
    ~NewGrid() {
        if (!file_) return;
        file_.reset();
        std::error_code ec;
        fs::remove(part_, ec);
    }
    const std::string& field() const { return field_; }
    // a plane, by one thread, or some rows of it from row j on
    void write(int64_t i, const std::vector<double>& v, int64_t j = 0) const {
        if (bytes_ == 8) return file_->write(v.data(), v.size() * 8, place(i, j));
        const std::vector<float> f(v.begin(), v.end());
        file_->write(f.data(), f.size() * 4, place(i, j));
    }
    std::vector<double> read(int64_t i) const { return read(i, 0, n_); }
    std::vector<double> read(int64_t i, int64_t j, int64_t rows) const {
        std::vector<double> v(size_t(rows * n_));
        if (bytes_ == 8) {
            file_->read(v.data(), v.size() * 8, place(i, j));
            return v;
        }
        std::vector<float> f(v.size());
        file_->read(f.data(), f.size() * 4, place(i, j));
        std::copy(f.begin(), f.end(), v.begin());
        return v;
    }
    // Done: put in place, with the record of what it is made of, and what is in it said
    void finish(double mean, double lo, double hi, const std::string& root, json::object record) {
        file_->finish();
        put_in_place(part_, path_);
        file_.reset();
        const FileStamp st = file_stamp(path_);
        record["size"] = st.size, record["mtime_ns"] = st.mtime_ns;
        update_manifest(root, [&](json::object& m) {
            if (!m.contains("tng_fields") || !m["tng_fields"].is_object()) m["tng_fields"] = json::object{};
            m["tng_fields"].as_object()[field_] = std::move(record);
        });
        const std::string unit = *row_.unit ? std::string(" ") + row_.unit : "";
        std::cout << row_.label << ": mean " << fmt_g(mean, 4) << ", from " << fmt_g(lo, 4) << " to " << fmt_g(hi, 4) << unit << "  (" << path_ << ")" << std::endl;
    }

private:
    size_t place(int64_t i, int64_t j) const { return size_t(i * n_ + j) * size_t(n_) * bytes_; }
    std::string field_;
    const fieldtable::Row& row_;
    int64_t n_;
    size_t bytes_;
    std::string path_, part_;
    std::optional<GridFile> file_;
};

// The least, the largest and the sum of a grid's planes
struct Range {
    double lo = std::numeric_limits<double>::max(), hi = -std::numeric_limits<double>::max(), sum = 0.;
    void add(const std::vector<double>& v) {
        for (const double x : v) lo = std::min(lo, x), hi = std::max(hi, x), sum += x;
    }
    void add(const Range& r) { lo = std::min(lo, r.lo), hi = std::max(hi, r.hi), sum += r.sum; }
};
Range over(const std::vector<Range>& planes) {
    Range all;
    for (const Range& r : planes) all.add(r);
    return all;
}

struct Settings {
    std::string root;
    int64_t n = 0;                                            // cells a side
    int bytes = 4;
    std::array<double, 3> lo{0, 0, 0};                        // the grid's corner, in boxes
    int64_t samples = 0;                                      // a side of a grid cell (0: by the gas cells)
    double memory = 0.;                                       // bytes there are
    std::map<std::string, json::object> records;              // of each field
};

int64_t samples_a_side(const Settings& set, int64_t cells) {
    return set.samples > 0 ? set.samples : std::max<int64_t>(1, int64_t(std::ceil(4. * std::cbrt(double(cells)) / double(set.n))));
}

void need_memory(const Settings& set, double bytes, const std::string& what) {
    if (bytes > set.memory) throw std::runtime_error(what + " needs " + gb::memory(bytes + kKept) + " of memory, " + gb::memory(set.memory + kKept) + " is free");
}

// a position as a fraction of the box, from the grid's corner
float in_box(double x, double box, double lo) {
    const double v = x / box - lo;
    const float f = float(v - std::floor(v));
    return f < 1.f ? f : 0.f;
}

std::vector<float> positions(const TngColumns& from, const Settings& set) {
    std::vector<float> x(size_t(3 * from.rows()));
    std::vector<double> v;
    const double box = from.box_mpc() * 1000.;
    std::atomic<bool> good{true};
    for (int64_t at = 0; at < from.rows(); at += kRows) {
        const int64_t m = std::min(kRows, from.rows() - at);
        from.read("Coordinates", at, m, v);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < 3 * m; i++) {
            if (!std::isfinite(v[size_t(i)])) good = false;
            x[size_t(3 * at + i)] = in_box(v[size_t(i)], box, set.lo[size_t(i % 3)]);
        }
    }
    if (!good) throw std::runtime_error(from.place("Coordinates") + ": a position that is not a number");
    return x;
}

// ---------------------------------------------------------------------------------------------------- the gas

// The temperature of TNG's gas in K, from the energy per mass in (km/s)^2 and the electrons per hydrogen atom
// (https://www.tng-project.org/data/docs/faq, "How do I compute the temperature"). The energy of star-forming gas is that of
// the model's equation of state, no temperature: 10^4 K by convention (Villaescusa-Navarro et al. 2018; TNG's own maps take the
// model's cold phase, 10^3 K).
double temperature(double energy, double electrons, double star_formation) {
    constexpr double kHydrogen = 0.76, kProton = 1.672622e-24, kBoltzmann = 1.380650e-16;     // cgs
    if (star_formation > 0.) return 1e4;
    const double weight = 4. / (1. + 3. * kHydrogen + 4. * kHydrogen * electrons) * kProton;
    return 2. / 3. * energy * 1e10 / kBoltzmann * weight;
}
constexpr double kSolar = 0.0127;                             // the metals' share of the Sun's mass, as TNG takes it
constexpr double kMicroGauss = 2.60191;                       // 1e6 (1e10 Msun/kpc^3)^(1/2) km/s in G

struct GasCell {
    float mass, heat, metals, field, volume;                  // mass, x T, x Z, volume x B^2, volume: a share each once 'hits' is known
    uint32_t hits;
};

void gas_fields(const TngColumns& gas, const std::vector<std::string>& names, const Settings& set) {
    const double t0 = now_s();
    const int64_t n = set.n, cells = gas.rows();
    if (cells >= int64_t(0xfffffff0u)) throw std::runtime_error("more than 4 billion gas cells");
    const int64_t s = samples_a_side(set, cells), g = n * s;
    constexpr size_t kSums = 5;
    const double plane = double(n * n) * double(kSums) * 8.;
    const int64_t slab = std::clamp<int64_t>(int64_t(1e9 / plane), 1, n);
    need_memory(set, 48. * double(cells) + plane * double(slab) + double(omp_get_max_threads()) * double(n * n) * 16., "the gas of " + std::to_string(cells) + " cells");
    say("gas: " + std::to_string(cells) + " cells, " + std::to_string(s * s * s) + (s > 1 ? " samples" : " sample") + " in each cell of the grid");
    auto wanted = [&](const char* name) { return std::find(names.begin(), names.end(), name) != names.end(); };
    const bool temperatures = wanted("gas_temperature"), metals = wanted("gas_metallicity"), magnetic = wanted("gas_magnetic");

    // ---- the cells, neighbours beside one another
    std::optional<NearestPoints> points;
    {
        const std::vector<float> x = positions(gas, set);
        points.emplace(x.data(), cells, 1.);
    }
    std::vector<GasCell> cell(static_cast<size_t>(cells));
    double all_mass = 0., all_volume = 0.;
    {
        std::vector<uint32_t> place(static_cast<size_t>(cells));
#pragma omp parallel for schedule(static)
        for (int64_t t = 0; t < cells; t++) place[points->point(uint32_t(t))] = uint32_t(t);
        const double a = gas.scale_factor(), box = std::pow(gas.box_mpc() * 1000., 3), unit = kMicroGauss / (a * a);
        std::vector<double> m, u, e, sf, z, rho, b;
        for (int64_t at = 0; at < cells; at += kRows) {
            const int64_t k = std::min(kRows, cells - at);
            gas.read("Masses", at, k, m);
            if (temperatures) gas.read("InternalEnergy", at, k, u), gas.read("ElectronAbundance", at, k, e), gas.read("StarFormationRate", at, k, sf);
            if (metals) gas.read("GFM_Metallicity", at, k, z);
            if (magnetic) gas.read("Density", at, k, rho), gas.read("MagneticField", at, k, b);
            if (magnetic && b.size() != 3 * size_t(k)) throw std::runtime_error("MagneticField without its three components");
            double sum = 0., volumes = 0.;
#pragma omp parallel for schedule(static) reduction(+ : sum, volumes)
            for (int64_t i = 0; i < k; i++) {
                const size_t q = size_t(i);
                GasCell& c = cell[place[size_t(at + i)]];
                c = {float(m[q]), 0.f, 0.f, 0.f, 0.f, 0u};
                if (temperatures) c.heat = float(m[q] * temperature(u[q], e[q], sf[q]));
                if (metals) c.metals = float(m[q] * z[q] / kSolar);
                if (magnetic) {
                    const double v = m[q] / rho[q] / box;
                    c.volume = float(v * double(n) * double(n) * double(n));                   // in cells of the grid
                    c.field = float(double(c.volume) * (b[3 * q] * b[3 * q] + b[3 * q + 1] * b[3 * q + 1] + b[3 * q + 2] * b[3 * q + 2]) * unit * unit);
                    volumes += v;
                }
                sum += m[q];
            }
            all_mass += sum, all_volume += volumes;
        }
        if (!(all_mass > 0.) || !std::isfinite(all_mass)) throw std::runtime_error(gas.place("Masses") + ": gas without mass, or a mass that is not a number");
        if (magnetic && std::fabs(all_volume - 1.) > 0.01)
            say("  WARNING: the gas cells' volumes add up to " + fmt_g(all_volume, 4) + " of the box");
    }

    // ---- each cell's samples counted, then its shares: a cell without one is handed to the grid cell it is in
    points->each(g, 0, g, s, [&](int64_t, int64_t, int64_t, uint32_t p) {
#pragma omp atomic
        cell[p].hits++;
    });
    std::vector<uint32_t> small;                              // without a sample, by the grid's planes
    std::vector<size_t> first(size_t(n) + 1, 0);
    auto grid_cell = [&](float x) { return std::min(n - 1, int64_t(double(x) * double(n))); };
    double small_mass = 0., apart = 0., known = 0.;
    {
        for (int64_t p = 0; p < cells; p++)
            if (cell[size_t(p)].hits == 0) first[size_t(grid_cell(points->position(uint32_t(p))[0])) + 1]++, small_mass += double(cell[size_t(p)].mass);
        for (size_t i = 0; i < size_t(n); i++) first[i + 1] += first[i];
        small.resize(first.back());
        std::vector<size_t> next(first.begin(), first.end() - 1);
        for (int64_t p = 0; p < cells; p++)
            if (cell[size_t(p)].hits == 0) small[next[size_t(grid_cell(points->position(uint32_t(p))[0]))]++] = uint32_t(p);
#pragma omp parallel for schedule(static) reduction(+ : apart, known)
        for (int64_t p = 0; p < cells; p++) {
            GasCell& c = cell[size_t(p)];
            if (c.hits == 0) continue;
            const double sampled = double(c.hits) / double(s * s * s), one = 1. / double(c.hits);
            if (c.hits >= 64) apart += std::fabs(sampled - double(c.volume)), known += double(c.volume);
            c.mass = float(c.mass * one), c.heat = float(c.heat * one), c.metals = float(c.metals * one), c.field = float(c.field * one), c.volume = float(c.volume * one);
        }
    }
    say("  " + fmt_g(100. * double(small.size()) / double(cells), 3) + "% of the cells, with " + fmt_g(100. * small_mass / all_mass, 3) + "% of the mass, are smaller than the samples' spacing" +
        (known > 0. ? "; the volumes of the large ones are TNG's within " + fmt_g(100. * apart / known, 2) + "%" : ""));

    // ---- the grid, a slab at a time
    std::vector<std::unique_ptr<NewGrid>> out;
    for (const std::string& name : names) out.push_back(std::make_unique<NewGrid>(name, set.root, n, set.bytes));
    std::vector<std::vector<Range>> ranges(out.size(), std::vector<Range>(size_t(n)));
    const double mean = all_mass / (double(n) * double(n) * double(n));
    std::vector<double> sums(size_t(slab * n * n) * kSums);
    double put = 0.;
    for (int64_t i0 = 0; i0 < n; i0 += slab) {
        const int64_t i1 = std::min(n, i0 + slab);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (i1 - i0) * n * n * int64_t(kSums); i++) sums[size_t(i)] = 0.;
        auto add = [&](double* to, const GasCell& c) {
            to[0] += double(c.mass), to[1] += double(c.heat), to[2] += double(c.metals), to[3] += double(c.field), to[4] += double(c.volume);
        };
        points->each(g, i0 * s, i1 * s, s, [&](int64_t i, int64_t j, int64_t k, uint32_t p) {
            add(&sums[size_t(((i / s - i0) * n + j / s) * n + k / s) * kSums], cell[p]);
        });
        ForEach planes;
        std::vector<double> plane_mass(size_t(i1 - i0), 0.);
#pragma omp parallel
        {
            std::vector<double> v(size_t(n * n));
            planes.run(i1 - i0, [&](int64_t q) {
                const int64_t i = i0 + q;
                double* const from = &sums[size_t(q * n * n) * kSums];
                for (size_t t = first[size_t(i)]; t < first[size_t(i) + 1]; t++) {
                    const float* x = points->position(small[t]);
                    add(from + size_t(grid_cell(x[1]) * n + grid_cell(x[2])) * kSums, cell[small[t]]);
                }
                for (size_t c = 0; c < v.size(); c++) plane_mass[size_t(q)] += from[c * kSums];
                for (size_t f = 0; f < out.size(); f++) {
                    const std::string& name = out[f]->field();
                    for (size_t c = 0; c < v.size(); c++) {
                        const double* a = from + c * kSums;
                        v[c] = name == "gas_density" ? a[0] / mean : name == "gas_temperature" ? a[1] / a[0] : name == "gas_metallicity" ? a[2] / a[0] : std::sqrt(a[3] / a[4]);
                    }
                    out[f]->write(i, v);
                    ranges[f][size_t(i)].add(v);
                }
            });
        }
        planes.check();
        put += std::accumulate(plane_mass.begin(), plane_mass.end(), 0.);
    }
    if (std::fabs(put / all_mass - 1.) > 1e-5) throw std::runtime_error("the grid holds " + fmt_g(put / all_mass, 8) + " of the gas mass");
    for (size_t f = 0; f < out.size(); f++) {
        const Range r = over(ranges[f]);
        if (!std::isfinite(r.sum)) throw std::runtime_error(names[f] + ": values that are not numbers, in TNG's columns already");
        out[f]->finish(r.sum / (double(n) * double(n) * double(n)), r.lo, r.hi, set.root, set.records.at(names[f]));
    }
    say("  " + duration_text(now_s() - t0));
}

// ---------------------------------------------------------------------------------------------------- at the dark matter

void dark_matter_fields(const TngColumns& dm, const std::vector<std::string>& names, const Settings& set) {
    const double t0 = now_s();
    const int64_t n = set.n, particles = dm.rows();
    struct Particle {
        float x[3], v[3], weight;
    };
    if (const std::string why = stdSweep::tooMany(size_t(particles)); !why.empty()) throw std::runtime_error("dark matter: " + why);
    // (13: the positions while the particles are filled, the sweep's order of them later)
    const double planes_of = double(n * n) * 8. * 4., held = double(particles) * (sizeof(Particle) + 13.), left = set.memory - held;
    const double spacing = double(n) / std::cbrt(double(particles));
    const stdSweep::Share share = stdSweep::share(left, double(n), spacing, planes_of, omp_get_max_threads());
    if (!share.fits) need_memory(set, held + share.tasks + share.planes, "the tessellation of " + std::to_string(particles) + " particles");
    say("dark matter: " + std::to_string(particles) + " particles, tessellated on " + std::to_string(share.threads) + (share.threads == 1 ? " thread" : " threads"));

    std::vector<Particle> p(static_cast<size_t>(particles));
    {
        const std::vector<float> x = positions(dm, set);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < particles; i++) p[size_t(i)] = {{x[size_t(3 * i)], x[size_t(3 * i + 1)], x[size_t(3 * i + 2)]}, {0.f, 0.f, 0.f}, 1.f};
    }
    std::vector<double> offset(names.size(), 0.);
    for (size_t f = 0; f < names.size(); f++) {
        const bool potential = names[f] == "tng_potential";
        const std::string column = potential ? "Potential" : "SubfindVelDisp";
        const double per_a = 1. / dm.scale_factor();
        std::vector<double> v;
        for (int64_t at = 0; at < particles; at += kRows) {
            const int64_t m = std::min(kRows, particles - at);
            dm.read(column, at, m, v);
            if (at == 0 && potential) offset[f] = std::accumulate(v.begin(), v.end(), 0.) / double(m) * per_a;   // (floats near zero)
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < m; i++) p[size_t(at + i)].v[f] = float(potential ? v[size_t(i)] * per_a - offset[f] : v[size_t(i)] * v[size_t(i)]);
        }
    }

    std::vector<std::unique_ptr<NewGrid>> out;
    for (const std::string& name : names) out.push_back(std::make_unique<NewGrid>(name, set.root, n, set.bytes));
    stdSweep::Input in;
    in.first = reinterpret_cast<const char*>(p.data());
    in.n = size_t(particles);
    in.stride = sizeof(Particle);
    in.position = offsetof(Particle, x), in.velocity = offsetof(Particle, v), in.weight = offsetof(Particle, weight);
    in.components = int(names.size());
    for (int d = 0; d < 3; d++) in.lo[d] = 0., in.length[d] = 1., in.grid[d] = long(n);
    in.meanDensity = 1e20 * double(particles);               // (the density is not used: this keeps it from filling its words)
    in.cells.velocity = true;
    // (a plane's rows come one after the other, from one thread: some at a time, or many threads' whole planes would add up)
    const int64_t together = std::max<int64_t>(1, 65536 / n);
    std::string no_file;
    std::mutex saying;
    const auto row = [&](long i, long j, const stdSweep::Rows& cells, const stdSweep::Rows&, bool more) {
        static thread_local std::vector<double> some[3];
        const int64_t at = j % together;
        for (size_t f = 0; f < out.size(); f++) {
            some[f].resize(size_t((at + 1) * n));
            for (int64_t k = 0; k < n; k++) some[f][size_t(at * n + k)] = double(cells.velocity[3 * k + int64_t(f)]);
            if (j + 1 < n && at + 1 < together) continue;
            try {
                if (more) {
                    const std::vector<double> before = out[f]->read(i, j - at, at + 1);
                    for (size_t c = 0; c < before.size(); c++) some[f][c] += before[c];
                }
                out[f]->write(i, some[f], j - at);
            } catch (const std::runtime_error& e) {
                const std::lock_guard<std::mutex> lock(saying);
                no_file = e.what();
                throw;
            }
        }
    };
    in.threads = share.threads;
    in.mostPlanes = size_t(std::max(share.planes, left - share.tasks) / planes_of) + 1;
    in.taskBytes = std::max(share.tasks, left - share.planes);
    stdSweep::Report report;
    const auto begins = [&](size_t done, size_t) {
        if (done == 0 && report.wanted > 0.)
            say("  the particles are so uneven that the densest part of the box needs " + gb::memory(report.wanted) + " of memory at once, more than the " + gb::memory(in.taskBytes) +
                " there are for it: expect swapping; with other programs closed it is faster");
    };
    if (std::string why; !stdSweep::run(in, row, begins, report, why))
        throw std::runtime_error(no_file.empty() ? "the tessellation of the dark matter failed: " + why + (report.ownFault ? ", which is a fault of the program: please report it" : "") : no_file);
    if (report.taskPoints < stdSweep::taskPoints) say("  clustered particles: in tasks of " + std::to_string(report.taskPoints) + " to stay within the memory");
    std::vector<Particle>().swap(p);

    // the potential's zero is the box's mean, as that of Lamina's own potential
    for (size_t f = 0; f < out.size(); f++) {
        const bool potential = names[f] == "tng_potential";
        auto pass = [&](double less, bool write) {
            std::vector<Range> ranges(static_cast<size_t>(n));
            ForEach planes;
#pragma omp parallel
            planes.run(n, [&](int64_t i) {
                std::vector<double> v = out[f]->read(i);
                if (write) {
                    for (double& x : v) x = potential ? x - less : std::max(x, 0.);
                    out[f]->write(i, v);
                }
                ranges[size_t(i)].add(v);
            });
            planes.check();
            return over(ranges);
        };
        const double count = double(n) * double(n) * double(n);
        const double mean = potential ? pass(0., false).sum / count : 0.;
        const Range r = pass(mean, true);
        if (!std::isfinite(r.sum)) throw std::runtime_error(names[f] + ": values that are not numbers, in TNG's columns already");
        if (potential) say("  the potential's mean over the box, " + fmt_g(mean + offset[f], 6) + " (km/s)², is taken off");
        out[f]->finish(r.sum / count, r.lo, r.hi, set.root, set.records.at(names[f]));
    }
    say("  " + duration_text(now_s() - t0));
}

}  // namespace

int run_tng_fields(int argc, char** argv) {
    std::string path, fields_text = "all", columns;
    int threads = 0;
    bool force = false;
    Settings set;
    InputOverrides ov;
    std::string listed;
    for (const TngField& f : tng_fields()) listed += (listed.empty() ? "" : ", ") + std::string(f.name);
    po::options_description opts(
        "lamina tng-fields <output> [options]\n\n"
        "TNG's own potential, velocity dispersion and gas (density, temperature, metallicity, magnetic field) as grids beside an "
        "output's, from the columns of its snapshot: the merged file, or the files that 'download_snapshots.sh --tng-fields' fetched.\n\n"
        "Options");
    opts.add_options()
        ("help,h", "show this help")
        ("fields", po::value(&fields_text), ("which, with commas between them (default: all there are columns for): " + listed).c_str())
        ("columns", po::value(&columns), "a snapshot file, or a folder with the chunks of one, to look in first")
        ("force", po::bool_switch(&force), "write grids that are up to date again")
        ("samples", po::value(&set.samples), "samples of the gas a side of a grid cell (default: four between two gas cells on average)")
        ("threads", po::value(&threads), "threads (default: all)");
    po::options_description hidden;
    hidden.add_options()("path", po::value(&path));
    po::options_description all;
    all.add(opts).add(hidden);
    po::positional_options_description pos;
    pos.add("path", 1);
    po::variables_map vm;
    if (!cli_parse("tng-fields", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help") || path.empty()) {
        (vm.count("help") ? std::cout : std::cerr) << opts << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    std::vector<std::string> names;
    for (size_t at = 0; at <= fields_text.size();) {
        const size_t end = std::min(fields_text.find(',', at), fields_text.size());
        std::string name = fields_text.substr(at, end - at);
        name.erase(std::remove(name.begin(), name.end(), ' '), name.end());
        at = end + 1;
        if (name.empty() || name == "all") continue;
        const auto& known = tng_fields();
        if (std::none_of(known.begin(), known.end(), [&](const TngField& f) { return name == f.name; })) {
            std::cerr << "lamina tng-fields: error: no field '" << name << "': " << listed << std::endl;
            return 2;
        }
        names.push_back(name);
    }
    if (set.samples < 0 || set.samples > 64) {
        std::cerr << "lamina tng-fields: error: --samples is a number from 1 to 64" << std::endl;
        return 2;
    }
    if (threads > 0) omp_set_num_threads(threads);
    h5::quiet();
    try {
        const OutputInput in = find_output(path, ov);
        if (in.kind != "grids" || in.dim != 3) throw std::runtime_error(in.root + ": this needs a 3D grid set");
        if (!in.box_known) throw std::runtime_error(in.root + ": no box size known");
        if (!in.frame.periodic) throw std::runtime_error(in.root + ": this needs the whole periodic box, not a region of it");
        std::vector<std::string> places = snapshot_files(in);
        const fs::path snapdir = fs::path(places.empty() ? in.root : places.front()).parent_path();
        const std::string of = snapdir.filename().generic_string(), snap = of.rfind("snapdir_", 0) == 0 ? of.substr(8) : "";
        std::vector<std::string> beside;                      // of the snapshot, wherever a copy of it lies, and of the output
        for (const std::string& file : places) beside.push_back(fs::path(file).parent_path().generic_string());
        beside.push_back(fs::path(in.root).parent_path().generic_string());
        for (const std::string& dir : beside)
            for (const std::string& p : tng_column_places(dir, {}))
                if (std::find(places.begin(), places.end(), p) == places.end()) places.push_back(p);
        if (!columns.empty()) places.insert(places.begin(), columns);
        if (!columns.empty() && !fs::exists(columns)) throw std::runtime_error("no " + columns);
        set.root = in.root, set.n = in.n, set.bytes = in.bytes;
        for (size_t d = 0; d < 3; d++) set.lo[d] = in.frame.lo_mpc[d] / in.frame.box_mpc();
        const std::string folder = fs::path(in.root).parent_path().generic_string();
        const auto section = manifest_section(in.root, "tng_fields");
        auto kept = [&](const std::string& name, const json::object& record) {
            const json::value* was = section ? section->if_contains(name) : nullptr;
            const FileStamp grid = file_stamp(in.root + ".a_" + fieldtable::find(name.c_str(), fieldtable::kAux)->suffix);
            if (force || !grid.ok() || grid.size != in.n * in.n * in.n * in.bytes || !was) return false;
            json::object now = record;
            now["size"] = grid.size, now["mtime_ns"] = grid.mtime_ns;
            return *was == json::value(now);
        };

        // one particle type after the other: what is wrong with one leaves the other's fields alone
        const std::string sim = snapdir.parent_path().filename().generic_string();
        const bool numbered = !snap.empty() && snap.find_first_not_of("0123456789") == std::string::npos;
        const std::vector<TngField> can = tng_fields_for(sim.size() > 5 && sim.compare(sim.size() - 5, 5, "-Dark") == 0, numbered ? std::stoll(snap) : 99);
        std::string missing, never, up_to_date;
        bool to_fetch = false, no_positions = false;
        if (access(folder.c_str(), W_OK) == 0) outputStageCleanStale(in.root);
        std::vector<std::string> errors;
        std::set<std::string> said;
        bool any = false, used = columns.empty(), away = false;
        for (const int type : {1, 0}) {
            std::vector<const TngField*> wanted;
            for (const TngField& f : tng_fields())
                if (f.type == type && (names.empty() || std::find(names.begin(), names.end(), f.name) != names.end())) wanted.push_back(&f);
            if (wanted.empty()) continue;
            try {
                const TngColumns from(type, places, snap);
                for (const std::string& note : from.notes())
                    if (said.insert(note).second) say("left out: " + note);
                used = used || from.uses(columns);
                away = away || from.away();
                if (from.rows()) {
                    const std::string at = from.place("Coordinates");
                    if (std::fabs(from.box_mpc() / in.frame.box_mpc() - 1.) > 1e-4)
                        throw std::runtime_error(at + ": a box of " + fmt_g(from.box_mpc(), 6) + " Mpc, the grid's is " + fmt_g(in.frame.box_mpc(), 6) + " Mpc");
                    if (std::isfinite(in.redshift) && std::fabs(from.scale_factor() * (1. + in.redshift) - 1.) > 1e-3)
                        throw std::runtime_error(at + ": at z = " + fmt_g(1. / from.scale_factor() - 1., 4) + ", the grid's snapshot is at z = " + fmt_g(in.redshift, 4));
                }
                std::vector<std::string> make;
                for (const TngField* f : wanted) {
                    if (const std::string lacks = missing_column(*f, from); !lacks.empty()) {
                        missing += std::string(missing.empty() ? "" : ", ") + f->name + " (no PartType" + std::to_string(type) + "/" + lacks + ")";
                        if (std::none_of(can.begin(), can.end(), [&](const TngField& c) { return std::string(c.name) == f->name; }))
                            never += std::string(never.empty() ? "" : ", ") + f->name;
                        else (type == 1 && lacks == "Coordinates" ? no_positions : to_fetch) = true;
                        continue;
                    }
                    json::object record;
                    json::array files, corner;
                    std::set<std::string> of;
                    std::vector<std::string> read = f->columns;
                    read.push_back("Coordinates");
                    for (const std::string& c : read)
                        for (const std::string& file : from.files(c)) of.insert(file);
                    for (const std::string& file : of) {
                        const FileStamp st = file_stamp(file);
                        files.push_back(json::object{{"name", fs::path(file).filename().generic_string()}, {"size", st.size}, {"mtime_ns", st.mtime_ns}});
                    }
                    for (const double lo : in.frame.lo_mpc) corner.push_back(lo);
                    record["from"] = files, record["corner_mpc"] = corner;
                    if (type == 0) record["samples"] = samples_a_side(set, from.rows());
                    any = true;
                    if (kept(f->name, record)) up_to_date += (up_to_date.empty() ? "" : ", ") + std::string(f->name);
                    else make.push_back(f->name), set.records[f->name] = std::move(record);
                }
                if (make.empty()) continue;
                for (const TngField* f : wanted)
                    for (const std::string& c : f->columns)
                        if (const std::string at = from.place(c); set.records.count(f->name) && from.unchecked(at) && said.insert(at).second)
                            say(at + ": no ParticleIDs to compare, its rows are taken to be in the order of " + from.place("Coordinates"));
                const double free = available_memory_bytes(), installed = physical_memory_bytes();
                set.memory = free > 0. ? free - kKept : 0.75 * installed;
                if (access(folder.c_str(), W_OK) != 0) throw std::runtime_error("cannot write beside " + in.root);
                const double written = double(make.size()) * std::pow(double(in.n), 3) * double(in.bytes) + kKept;
                if (disk_free_bytes(folder) < written) throw std::runtime_error(folder + " needs " + gb::disk(written) + " free");
                if (type == 1) dark_matter_fields(from, make, set);
                else gas_fields(from, make, set);
            } catch (const std::exception& e) {
                errors.push_back(e.what());
            }
        }
        if (!up_to_date.empty()) std::cout << in.root << ": up to date (" << up_to_date << ")" << std::endl;
        if (!used) errors.push_back(columns + ": no columns" + (snap.empty() ? "" : " of snapshot " + snap) + " to read there");
        if (!missing.empty() && (!names.empty() || (!any && errors.empty())))
            errors.push_back("no columns for " + missing + (never.empty() ? "" : "; TNG has no " + never + " in this snapshot") +
                             (no_positions ? "; the dark matter's positions are in the merged snapshot, which is not there" : "") +
                             (to_fetch && !away ? "; 'scripts/download_snapshots.sh --tng-fields' fetches " + std::string(never.empty() ? "them" : "the others") : ""));
        else if (!missing.empty()) say("not made: " + missing);
        for (const std::string& e : errors) std::cerr << "lamina tng-fields: error: " << e << std::endl;
        return errors.empty() ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "lamina tng-fields: error: " << e.what() << std::endl;
        return 1;
    }
}

}  // namespace lamina
