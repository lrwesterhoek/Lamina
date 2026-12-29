// What a slice cuts of the caustic skeleton, and the tides on it: lines and dots over a map.
#pragma once
#include <array>
#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "caustic_skeleton.h"
#include "explore_data.h"
#include "volume3d.h"

namespace lamina::explore::marks {

using P2 = std::array<double, 2>;

// A plane across 'axis' of a periodic box, and the part of it shown: along rest[0] from lo[0] to hi[0], along rest[1] from
// lo[1] to hi[1]. In fractions of the box from its corner; the part may reach past the box's edges
struct Plane {
    int axis = 2;
    double at = 0.5;
    std::array<int, 2> rest{0, 1};
    P2 lo{0, 0}, hi{1, 1};
    bool operator==(const Plane&) const = default;
};

// ----------------------------------------------------------------------------------------------- the caustic skeleton
struct SkeletonCut {
    std::vector<std::vector<P2>> walls;            // the plane's cuts through the walls' triangles, joined into lines
    std::vector<P2> swallowtail, umbilic;          // where the filaments cross the plane
};
// A skeleton with its triangles listed by where they lie along each axis, so that a plane finds its own at once
class SkeletonSlices {
public:
    explicit SkeletonSlices(std::shared_ptr<const skel::Skeleton> s);
    // inside the part shown, with every periodic image there; the walls' points that lie within 'within' (a fraction of the
    // box) of the line without them are left out
    SkeletonCut cut(const Plane& p, double within = 0) const;
    const skel::Skeleton& skeleton() const { return *s_; }

private:
    std::shared_ptr<const skel::Skeleton> s_;
    int64_t bins_ = 1;
    std::array<std::vector<uint32_t>, 3> tri_;     // triangle numbers, those of bin b from first_[b] on
    std::array<std::vector<int64_t>, 3> first_;
};

// ------------------------------------------------------------------------------------------------------------ the tides
// The tidal field of the density contrast d smoothed with a Gaussian: d_a d_b phi - d/3 (a = b), nabla^2 phi = d. Its largest
// eigenvalue is the strongest compression, along that eigenvector: across a wall, towards a void outside it, around a halo.
// The field is kept as the few modes the smoothing leaves (beyond k sigma = kReach they are under 1e-6 of the amplitude), so
// that its value at any point of any plane is exact.
class Tides {
public:
    static constexpr double kReach = 5.5;
    struct Bar {
        P2 at;                                     // on the plane (fractions of the box)
        std::array<double, 3> axis;                // of unit length, along the box's axes (either way)
        double strength;                           // the eigenvalue
    };
    // the strongest compression at every pair of a place along rest[0] and one along rest[1]
    std::vector<Bar> bars(const Plane& p, const std::vector<double>& x, const std::vector<double>& y) const;
    double strong() const { return strong_; }      // 95% of the box has a smaller eigenvalue
    double smoothing() const { return smoothing_; }
    int64_t bytes() const { return int64_t(modes_.size() * sizeof(float)); }

private:
    friend std::shared_ptr<const Tides> tides(const std::shared_ptr<const OutputSet>&, double, vol::Progress*);
    double smoothing_ = 0, strong_ = 0;
    int64_t K_ = 0;                                // modes -K..K along the first two axes, 0..K along the third
    std::vector<float> modes_;                     // of d, for places in fractions of the box; the third axis's others doubled
    // the last plane's own modes (a zoom or a drag asks for the same plane again)
    using Flat = std::vector<std::complex<double>>;
    std::shared_ptr<const Flat> flat(const Plane& p) const;
    mutable std::mutex lock_;
    mutable Plane flat_of_;
    mutable std::shared_ptr<const Flat> flat_;
};

// '' where an output has them, else why not in a few words
std::string tides_why(const OutputSet* o);
double least_tides_smoothing(const OutputSet& o);  // Mpc: two cells, and what the kept modes allow
double tides_bytes(const OutputSet& o, double smoothing);              // the memory it takes to make them
bool tides_kept(const OutputSet& o, double smoothing);
// of an output's density, smoothed by 'smoothing' Mpc; the last few stay in memory. Throws std::runtime_error, vol::Cancelled
std::shared_ptr<const Tides> tides(const std::shared_ptr<const OutputSet>& o, double smoothing, vol::Progress* progress = nullptr);
std::string tides_key(const OutputSet& o, double smoothing);           // the density's file as it is now, and the smoothing
int64_t tides_held();                              // the bytes of those in memory
int64_t drop_tides();                              // forget them; the bytes freed

}  // namespace lamina::explore::marks
