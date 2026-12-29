// The data side of the Explore tab (tests/reference/gui/grids.py), no Qt: the field tables, which runs have grids (every
// simulation under the data root, run_layout.h, and the custom-snapshot output folders), and what each run's grids are
// (dimension, cells, precision, box, redshift, the fields a map can show and how their velocity derivatives are meant).
#pragma once
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <boost/json.hpp>

#include "run_layout.h"
#include "theory.h"
#include "util.h"

namespace lamina::explore {

namespace json = boost::json;

// ---- the field tables (grids.FIELDS and friends)
struct Field {
    std::string name, suffix;
    int ncomp = 1;
    bool ps_only = false;
};
const std::vector<Field>& fields();                       // dtfelib's + scalar, scalar_gradient, velocity_std
const Field* field(const std::string& name);
const std::vector<std::pair<std::string, std::string>>& field_labels();   // menu order
std::string field_label_base(const std::string& name);    // FIELD_LABELS.get(name, name)
std::string field_help(const std::string& name);          // FIELD_HELP ('' when none)
std::string field_unit(const std::string& name);          // FIELD_UNITS ('' for a number or a count)
std::optional<double> scale_exp(const std::string& name); // u-units -> peculiar km/s exponent of a
int ncomp_of(const std::string& name, int dim = 3);
std::vector<std::string> components(const std::string& name, int ncomp, int dim = 3);
// how a map reads a cell's values: the one at 'at'; the length of all; the trace of a d x d tensor (d = at); or the
// magnitude of a traceless symmetric tensor (shear_magnitude). A component the field doesn't have: its first
struct ComponentRule {
    enum class Kind { one, norm, trace, magnitude } kind = Kind::one;
    int at = 0;
};
ComponentRule component_rule(const std::string& name, int ncomp, int dim, const std::string& component);
// sqrt(s_ij s_ij) of a shear tensor as the grids store it, (xx, xy, xz, yy, yz) or (xx, xy): the last diagonal value is
// minus the others' sum
constexpr bool shear_diagonal(int c) { return c == 0 || c == 3; }
template <class T>
inline double shear_magnitude(const T* s, int ncomp) {
    double acc = 0.0, sum = 0.0;
    for (int c = 0; c < ncomp; c++) {
        const double x = double(s[c]);
        if (shear_diagonal(c)) acc += x * x, sum += x;
        else acc += 2.0 * (x * x);
    }
    return std::sqrt(acc + sum * sum);
}
bool is_gradient_field(const std::string& name);          // the velocity derivatives (MEAN_FIELD_NAMES)
bool is_curl_field(const std::string& name);
bool is_vector_field(const std::string& name);
bool is_shear_field(const std::string& name);
// the Component menu's first entry for a velocity: the vectors in the slice's plane drawn as arrows. No component of the
// grid: such a map's other numbers are the 'norm''s
inline constexpr const char* kVectors = "vectors";
bool shows_vectors(const std::string& name, int ncomp, int dim);
bool log_default_name(const std::string& name);           // LOG_DEFAULT
bool diverging_name(const std::string& name);             // DIVERGING
std::string component_text(const std::string& component);     // as the menus say it
std::string component_suffix(const std::string& component);     // ... after the field's name in a title or on a colour bar
// A map of 'caustic_class' shows one part of a cell's flags (src/CGAL_triangulation/ps_caustic_class.h): "class", how many
// axes have collapsed at most; "umbilic", "cusp", "swallowtail", 1 where flagged, else 0. NaN: a cell without a class
bool is_class_part(const std::string& component);
double class_part(double flags, const std::string& component);
// the colours (named_colours) of a class or flag, or of a grid of classes; "" for a quantity
std::string class_cmap(const std::string& field, const std::string& component, int dim);
// a cell of 'fold_class' or 'nexus_class' holds the number of a class: shown as stored, never averaged or smoothed
bool is_class_field(const std::string& name);
// "axes collapsed: 2 (filament)", "fold class: wall"
std::string class_words(double value, const std::string& field, const std::string& component, int dim);
std::string colourbar_label(const std::string& label, const std::string& field, const std::string& component, bool log);
inline constexpr const char* kPsPrefix = "ps_output";
inline constexpr const char* kDtfePrefix = "output";

// (n, bytes per value) of a raw n^dim x ncomp float32 / float64 grid file; nullopt when the size fits neither
std::optional<std::pair<int64_t, int>> grid_shape(const std::string& path, int ncomp, int dim = 3);

struct FieldFile {
    std::string name, path;
    int ncomp = 1;
    bool averaged = true;
};

std::mutex& memo_lock();                         // held while any Memo is copied
// What an output works out once and keeps, whichever thread asks first (two at once: both work it out, the same). An answer
// that still lacks a header (util.h RememberedOnly) is not kept
template <class T>
class Memo {
public:
    Memo() = default;
    Memo(const Memo& o) : v_(o.get()) {}
    Memo& operator=(const Memo& o) {
        put(o.get());
        return *this;
    }
    std::optional<T> get() const {
        const std::lock_guard<std::mutex> l(memo_lock());
        return v_;
    }
    T keep(T x) const {
        if (!RememberedOnly::left()) put(x);
        return x;
    }
    void reset() { put(std::nullopt); }

private:
    void put(std::optional<T> x) const {
        const std::lock_guard<std::mutex> l(memo_lock());
        v_ = std::move(x);
    }
    mutable std::optional<T> v_;
};

using Box = std::pair<std::vector<double>, std::vector<double>>;    // (lo, hi) corners in Mpc, 2 or 3 entries each

// The grid files of one run: '<dir>/<prefix>.*' (grids.OutputSet). dim 2 or 3, else the settings sidecar's, else read
// off the file sizes.
class OutputSet {
public:
    OutputSet(const std::string& root, std::optional<Box> box = std::nullopt, std::optional<double> redshift = std::nullopt,
              const std::string& title = "", std::optional<int> dim = std::nullopt, const std::string& sim = "",
              std::optional<int64_t> snap = std::nullopt);
    explicit operator bool() const { return !files.empty() && n > 0; }

    std::string root, dir, prefix, title, sim;
    std::string group;                                    // '' (by sim: a simulation or the custom snapshots), or
                                                          // kGroupOpened: opened by hand (Open Output…)
    std::shared_ptr<const runs::Run> run;                 // the simulation: its kind, box and particles (null: custom)
    json::object implied;                                 // a run's grids without a sidecar: what its marker file tells
    std::optional<int64_t> snap;
    int dim = 3;
    int64_t n = 0;
    int bytes = 4;                                        // the dtype: 4 float32, 8 float64
    std::vector<FieldFile> files;                         // FIELDS order
    std::optional<Box> box;
    std::optional<double> redshift;
    // a coarse copy's output (grids.CoarseOutputSet, explore_slice.h coarse_output): the full output it copies and its
    // cells per side; what depends on the run rather than on the grids (estimator, factors, the mean field) is parent's
    std::shared_ptr<const OutputSet> parent;
    int64_t level = 0;

    const FieldFile* file(const std::string& name) const;
    // this output as it would be with these fields too, their files not made yet
    std::shared_ptr<OutputSet> with(const std::vector<std::string>& more) const;
    bool has(const std::string& name) const { return file(name) != nullptr; }
    std::vector<std::string> field_names() const;         // fields(): stored + derived, FIELD_LABELS order
    std::vector<std::pair<std::string, int>> derived_fields() const;
    int ncomp(const std::string& name) const;
    std::vector<double> lo() const;                       // three entries
    std::vector<double> length() const;                   // three entries (a 2D grid's z: 0; no box: cell units)
    double cell(int axis, int64_t m = 0) const;           // a cell's side along an axis, of 'm' cells a side (0: its own)
    bool equal_sides() const;
    // a smoothing's Gaussian width in cells ('m' a side, 0: its own); none (0) in a box with unequal sides
    double smooth_cells(double mpc, int64_t m = 0) const;
    bool is_ps() const;                                   // PS-DTFE's grids (else standard DTFE's)
    std::string estimator_label() const;                  // 'PS-DTFE' | 'DTFE'
    std::string type_label() const;
    std::string mean_field_reason() const;                // '' when the mean field can be computed
    // the grid is a whole periodic box (the sidecar's 'periodic', default yes, and no 'window'): its planes wrap at
    // their edges (smoothing, contours); else they end there (smoothing mirrors)
    bool wraps() const;
    // the first of the k cells centred on the grid's cell 'index' along an axis, on a grid of 'm' cells a side (0: its
    // own): where the planes wrap it may lie before cell 0 or the last run past the end, elsewhere they are moved inside
    int64_t slab_first(int64_t index, int64_t k, int64_t m = 0) const;
    bool face_gradient() const;
    std::string elements() const;                         // '--ps-elements' of its run ('' = the Delaunay tetrahedra)
    std::string gradient_family(const std::string& name, const std::string& gradient = "stored") const;
    // the PS derivatives a comparison with 'b' takes on both sides: 'gradient' where it is the same quantity in both,
    // else the mean field where both can give it (else 'gradient': compared_label names each side's)
    std::string shared_gradient(const OutputSet& b, const std::string& name, const std::string& gradient) const;
    bool from_velocity(const std::string& name, const std::string& gradient = "stored") const;
    // the mean-field grid of 'name' the pipeline ('lamina meanfield') wrote for this velocity grid, when it did (its
    // stamp vouches for it and the file has the grid's size); empty otherwise
    std::string mean_field_file(const std::string& name) const;
    std::string written_mean_field(const std::string& name) const;       // ... beside these grids, for a parent's coarse copy too
    // from_velocity and no such grid written: the map is computed from the velocity grid, plane by plane
    bool computes_mean_field(const std::string& name, const std::string& gradient = "stored") const;
    double velocity_factor(const std::string& name) const;
    std::string scalar_dataset() const;
    std::pair<double, std::string> scalar_units() const;
    std::optional<std::string> snapshot_file() const;
    std::optional<double> hubble() const;                 // the h of an h-free box (saved figures' Mpc/h)
    std::string field_key(const std::string& name) const;
    std::string field_label(const std::string& name, const std::string& family = "",
                            std::optional<bool> qualify = std::nullopt) const;
    bool diverging(const std::string& name, const std::string& component = "") const;
    bool log_default(const std::string& name, const std::string& component = "") const;
    std::optional<json::object> sidecar() const;
    // what the menus and a map ask of the small files beside the grids, read now (the search's thread does it for all)
    void learn() const;
    void learn_headers() const;                           // ... and of the snapshot's header

private:
    struct Beside;                                        // the small files beside the grids, as last read
    std::shared_ptr<Beside> beside_;
    Memo<bool> ps_, face_;
    Memo<std::string> mf_reason_, scalar_ds_, elements_;
    Memo<std::pair<double, std::string>> scalar_units_;
    Memo<std::optional<double>> hubble_;
    Memo<std::vector<std::pair<std::string, int>>> derived_;
};

// the label of what a comparison of 'a' with 'b' shows, with each side's definition where the two differ
std::string compared_label(const OutputSet& a, const OutputSet& b, const std::string& name, const std::string& gradient);
// the side of the simulation's whole box (Mpc), also of an output of a part of it
double simulation_box(const OutputSet& o);

std::optional<json::object> sidecar(const std::string& root);               // '<root>.gui.json'
// A snapshot's value by Gadget's name (h5::snapshot_value; nullopt: unreadable or absent), remembered (util.h)
std::optional<double> header_value(const std::string& file, const std::string& attr);
// The cosmology of a snapshot as the tools find it (theory::find_cosmology), from what is remembered of its file; 'beside'
// is where its run's twin.json or zoom.json is looked for when the file is gone
theory::FoundCosmo cosmology(const std::string& snapshot, const std::string& beside);
theory::FoundCosmo cosmology(const OutputSet& o);
std::string cosmology_note(const theory::FoundCosmo& f);      // what a view says where Planck 2015's had to be taken ('': nowhere)
// whether cosmology() opens no file for this output: for the window's thread, which would wait for whatever else reads with
// HDF5 (it asks under a LastAnswers then)
bool cosmology_known(const OutputSet& o);
std::optional<Box> custom_box(const json::object& settings);
std::optional<double> custom_redshift(const json::object& settings);
// the first menu's entries of outputs without a simulation (explore.py GROUP_CUSTOM, GROUP_OPENED)
inline constexpr const char* kGroupCustom = "Own files";
inline constexpr const char* kGroupOpened = "Opened files";
inline constexpr const char* kLog10 = "log₁₀ ";              // before the label of values drawn as their logarithm
inline constexpr const char* kKilled = "stopped by the system: most likely out of memory";      // a program ended by SIGKILL
// the first menu's entry an output belongs to: its simulation, else its group (opened by hand), else the custom snapshots
std::string output_group(const OutputSet& o);
// Open Output (explore._open_other, extended: Luuk's choice of 16 Dec): the output a file belongs to -- any of its grid
// files ('<root>.a_<suffix>' or '<root>.<suffix>' of any field) or its settings sidecar '<root>.gui.json' -- and every
// output with a grid file in a folder (not below it), by name
std::string output_root_of(const std::string& file);
std::vector<std::string> output_roots_in(const std::string& folder);
// an output opened by hand: its sidecar's box, redshift and dimension (titled 'opened · <dir>/<prefix>'); falsy when no
// grid next to it can be read
std::shared_ptr<OutputSet> opened_output(const std::string& root);
// "PS-DTFE", "PS-DTFE, curved cells", "Standard DTFE": how the grids were made, for the table of all runs
std::string method_label(const OutputSet& o);
int64_t output_bytes(const OutputSet& o);                 // of its grid files
double output_date(const OutputSet& o);                   // when the first one was written, seconds since 1970 (0: gone)
// the kind of simulation an output belongs to, and the menus' order: its kind, box, particles (finest first) and name;
// then the snapshot, the grid (finest first) and PS-DTFE before standard DTFE
runs::Kind output_kind(const OutputSet& o);
bool output_less(const OutputSet& a, const OutputSet& b);
// the simulations of these outputs in that order, one output of each (the first menu's entries)
std::vector<std::shared_ptr<const OutputSet>> output_sims(const std::vector<std::shared_ptr<const OutputSet>>& outputs);
// one number or place per snapshot of a run: the snapshot's number, else its redshift, else its folder
std::string output_moment(const OutputSet& o);
// (menu title, run) for every run with grids: every simulation under the data root, wherever in it its grids are, then
// the custom output folders and the runs in them. 'only': of these outputs (their roots) alone, looked for in their own
// folders
std::vector<std::pair<std::string, std::shared_ptr<OutputSet>>> find_outputs(const std::string& data_root,
                                                                             const std::vector<std::string>& extra_dirs,
                                                                             const std::set<std::string>& only = {});
// two searches found the same output, described the same way (its files, box, redshift, title, run)
bool same_output(const OutputSet& a, const OutputSet& b);
double dark_particles(const std::string& snapshot);        // of all its files, by its header (remembered); 0: not known
bool sim_less(const std::string& a, const std::string& b);                  // sim_sort_key order

}  // namespace lamina::explore
