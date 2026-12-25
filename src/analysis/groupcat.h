// A simulation's own files besides the grids, as python/dtfelib/groupcat.py and environment.py read them: the FoF/Subfind
// group catalogues (the fof_subhalo_tab chunks, or the merged combined_fof_subhalo_tab file), a subhalo's member particles
// from the raw snapshot chunks (the particles are in FoF-group order, so a subhalo's range follows from the group and
// subhalo lengths, no offset files needed), the redshift table and the box in ckpc/h. Units are raw TNG units (ckpc/h,
// 1e10 Msun/h): a merged h-free file is restored by its markers.
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "h5util.h"

namespace lamina {

// A file a reader needs is not there or cannot be opened (groupcat.py's FileNotFoundError / IOError): the caller skips
// that snapshot's measurement, as the Python did.
struct DataMissing : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// groupcat.redshift_table: snap -> z from the group catalogue and snapshot headers on disk, log(a) interpolated in
// between (and held at the end values outside), up to snapshot 99 or the last header past it; the anchors alone when
// fewer than two.
std::map<int64_t, double> redshift_table(const std::filesystem::path& sim_root);

// environment.box_ckpc_h: the box in ckpc/h from a raw snapshot chunk, a group catalogue chunk, else the merged snapshot
// (h-free BoxSize x h). Throws std::runtime_error without any.
double box_ckpc_h(const std::filesystem::path& sim_root, const std::filesystem::path& snapdir, int64_t snap);

// groupcat._groupcat_files: the merged catalogue of 'snap' when present, else its chunks by number; empty when none.
std::vector<std::string> groupcat_files(const std::filesystem::path& sim_root, int64_t snap);

struct GroupcatHeader {
    double redshift = 0, hubble = 0, box_ckpc_h = 0, time = 0;
};
// groupcat.header: the first catalogue file's header (a merged file's BoxSize back in ckpc/h). Throws DataMissing when
// the snapshot has no catalogue.
GroupcatHeader groupcat_header(const std::filesystem::path& sim_root, int64_t snap);

// groupcat.subhalo_particle_range for several subhalos of one snapshot: (global offset, length) of each one's dark
// matter particles in the group-ordered snapshot. Throws DataMissing without a catalogue (or an unreadable one),
// std::runtime_error when a subhalo is not in it or lies outside its group's contiguous range (a damaged catalogue).
// With 'groups', also each subhalo's FoF group's (offset, length): its members, satellites and fuzz with it.
std::vector<std::pair<int64_t, int64_t>> subhalo_particle_ranges(const std::filesystem::path& sim_root, int64_t snap,
                                                                 const std::vector<int64_t>& subfind_ids,
                                                                 std::vector<std::pair<int64_t, int64_t>>* groups = nullptr);

// The dark matter particles of every group's satellite subhalos in the group-ordered snapshot: for each group with more
// than one subhalo, [offset + its central's length, offset + all its subhalos' lengths) (a group's particles come by
// subhalo, the central first, then the fuzz). Sorted and disjoint, (begin, end). Throws DataMissing without a
// catalogue (or an unreadable one), std::runtime_error when its columns disagree (a damaged catalogue).
std::vector<std::pair<int64_t, int64_t>> satellite_particle_ranges(const std::filesystem::path& sim_root, int64_t snap);

// The dark matter coordinates of one snapshot, as groupcat.read_subhalo_coordinates reads them: the raw chunks
// snap_NNN.K.hdf5 by K, else the merged combined_NNN.hdf5 (h-free: times its HubbleParam, back to ckpc/h). A chunk's
// header is read when the range first reaches it.
class SnapshotParticles {
public:
    // Throws DataMissing when the snapshot has neither.
    SnapshotParticles(const std::filesystem::path& snapdir, int64_t snap);
    // The comoving coordinates (ckpc/h, (m, 3) row-major) of particles [offset, offset + length), every step-th one
    // (step = length / max_particles + 1) above max_particles; empty for length 0. Throws DataMissing when the chunks
    // end early or one cannot be opened.
    std::vector<double> coordinates(int64_t offset, int64_t length, int64_t max_particles);
    // The same positions, every one, as the snapshot stores them (float32, or float64) to be multiplied by factor().
    struct Stored {
        std::vector<float> f;
        std::vector<double> d;       // (filled where the snapshot's are float64)
        double at(size_t i) const { return d.empty() ? double(f[i]) : d[i]; }
    };
    Stored stored_coordinates(int64_t offset, int64_t length);
    double factor() const { return h_rescale_; }
    // The dark matter particles of all the files (each header read once). Throws DataMissing when one cannot be opened.
    int64_t total();
    // The velocities of the same particles as the snapshot stores them (km/s over sqrt(a): times sqrt(a) the peculiar
    // velocity), (length, 3) row-major, every one; and their ParticleIDs. Throw as coordinates() does.
    std::vector<float> velocities(int64_t offset, int64_t length);
    std::vector<uint64_t> ids(int64_t offset, int64_t length);

private:
    // rows [offset, offset + length) of PartType1/<field> across the files into dst (what: 0 double x 3, 1 float x 3,
    // 2 uint64)
    void read_field(const std::string& field, int what, int64_t offset, int64_t length, void* dst);
    bool stored_float32();             // the Coordinates of the first file that has them
    hid_t open(size_t k);              // file k, the last one opened kept open
    std::vector<std::string> files_;
    h5::Id last_;
    size_t last_at_ = 0;
    std::vector<int64_t> count_;      // particles per file, -1 until its header is read
    double h_rescale_ = 1.0;
    int f32_ = -1;                     // stored_float32(), -1 until asked
};

struct HaloShape {
    double a = 0, b = 0, c = 0;       // axis lengths (relative), a >= b >= c
    double b_over_a = 0, c_over_a = 0, triaxiality = 0;
    std::array<std::array<double, 3>, 3> axes{};   // unit eigenvectors: major, intermediate, minor
};
// groupcat.shape_from_coords: the mass tensor of an equal-mass particle set about 'center' (periodic minimum image in a
// box of box_ckpc_h), summed particle by particle as numpy's mean over the first axis, its eigenvectors with the sign
// that makes the largest component positive. NaN ratios where a = 0, a NaN triaxiality where a = c.
HaloShape shape_from_coords(const std::vector<double>& coords, const double center[3], double box_ckpc_h);
// The same from the offsets from the center (nearest image), (n, 3).
HaloShape shape_from_offsets(const std::vector<double>& d);

}  // namespace lamina
