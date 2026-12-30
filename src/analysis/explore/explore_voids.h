// The Explore map's voids without Qt: a 'lamina voids --json' catalogue read as the map uses it, the ellipsoids drawn
// at half the depth (the one place their size is computed), the ellipsoid sample, where ellipsoids cut the shown slice
// (image pixels), the centres' marks, picking an outline, the field extrema drawn with them and the inspector's texts.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "explore_data.h"
#include "../runs/run_times.h"

namespace lamina::explore {

// ---- the catalogue
struct DrawnEllipsoids {
    std::vector<std::array<double, 3>> semi;     // a, b, c (Mpc; NaN where none)
    std::vector<std::array<double, 9>> dirs;     // the catalogue's axes as rows (NaN where none)
    std::vector<std::array<double, 9>> M;        // centre + M u, |u| <= 1: M = dirs^T diag(semi)
    std::vector<bool> ok;                        // drawn: delta < 0 and a minimum along every axis
    std::vector<double> r;                       // R_ell = (a b c)^(1/3)
};

struct VoidCatalogue {
    boost::json::object raw;                     // the JSON as lamina printed it
    std::vector<std::array<double, 3>> centres;  // Mpc
    std::vector<double> r_v, r_eff, delta;       // NaN where none
    std::vector<bool> resolved, distinct, deep;
    double box = 0, cell = 0, sigma = 0;
    int64_t n_grid = 0, coarsened = 1;
    bool periodic = true;
    std::vector<double> lo;
    DrawnEllipsoids drawn;
    std::vector<bool> shown;                     // the distinct voids
    std::vector<bool> shown_ell;                 // the ellipsoids' sample (ellipsoid_sample)
    // the largest voids that hardly overlap (presets3d.h add_largest): their spheres, the sample, and whether these are still
    // the ellipsoids' mean radii
    std::vector<double> r_largest;
    std::vector<bool> shown_largest;
    bool early = false;
    size_t size() const { return centres.size(); }
};

// what the screen says of a search's result it cannot use
inline constexpr const char* kUnreadable = "the result could not be read";
inline constexpr const char* kOtherBox = "the result found is for another box";
// The catalogue from lamina's JSON; throws std::invalid_argument (kUnreadable) on a malformed one
VoidCatalogue read_catalogue(const boost::json::object& j);
// '' when the catalogue lies in the map's frame (its lo corner and box), else kOtherBox: no outlines are drawn
std::string frame_mismatch(const VoidCatalogue& c, const OutputSet& o);
DrawnEllipsoids drawn_ellipsoids(const boost::json::object& res);
constexpr double kEllMaxAxisRatio = 10.0;
bool fits_well(const DrawnEllipsoids& d, size_t k);            // it has one, no needle
std::vector<bool> ellipsoid_sample(const boost::json::object& res, const DrawnEllipsoids& d);

// ---- what a slice shows
struct Circle {
    double x, y, rx, ry;
    int64_t k;
};
struct Ellipse {
    double x, y, rx, ry, angle;                  // rx >= ry; the rx axis at 'angle' degrees (image frame, y down)
    int64_t k;
};
struct Mark {
    double x, y;
    int64_t k;
    bool own;                                    // the minimum's own layer
};
struct Cut {                                     // the cut is (x, y) + L (cos t, sin t)
    double x, y;
    std::array<double, 4> L;                     // 2 x 2, row major (texture pixels)
    int64_t k;
};
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;              // row major

std::array<int, 2> rest_axes(int axis);
std::vector<Circle> void_circles(const std::vector<Vec3>& centres, const std::vector<double>& radii, double box,
                                 int axis, double position, std::array<int, 2> rest, std::array<double, 2> lo,
                                 std::array<double, 2> hi, double n0, double n1, bool periodic = true);
std::vector<Cut> plane_cuts(const std::vector<Vec3>& centres, const std::vector<Mat3>& M, double box, int axis,
                            double pos, std::array<double, 2> lo, std::array<double, 2> hi, double width,
                            double height, bool periodic = true);
std::vector<Ellipse> void_ellipses(const std::vector<Vec3>& centres, const std::vector<Mat3>& M, double box, int axis,
                                   double position, std::array<int, 2> rest, std::array<double, 2> lo,
                                   std::array<double, 2> hi, double n0, double n1, bool periodic = true);
std::vector<Mark> void_marks(const std::vector<Vec3>& centres, const std::vector<double>& reach, double box, int axis,
                             double position, std::array<int, 2> rest, std::array<double, 2> lo,
                             std::array<double, 2> hi, double n0, double n1, double half, bool periodic = true);

// the voids to draw as ellipsoids
struct VoidSet {
    std::vector<int64_t> rows;
    std::vector<Vec3> centres;
    std::vector<Mat3> M;
    double box = 0;
};
VoidSet void_set(const VoidCatalogue& c, const std::vector<int64_t>& rows);
// the rows of a sample whose radius lies in [lo, hi] (0 = no bound)
std::vector<int64_t> void_rows(const std::vector<bool>& sample, const std::vector<double>& radius, double lo, double hi);

struct Overlay {
    std::vector<Ellipse> ellipses;
    std::vector<Mark> marks;                     // the centres in the map's own layer
};
Overlay void_overlay(const VoidSet& v, int axis, double position, std::array<int, 2> rest, std::array<double, 2> lo,
                     std::array<double, 2> hi, double n0, double n1, double half, bool periodic = true);
// an ellipse in axes scaled by k0 along x and k1 along y: (rx', ry', angle')
std::array<double, 3> scale_ellipse(double rx, double ry, double angle, double k0, double k1);
// the catalogue row under image position (x, y): the smallest outline holding it, else the nearest mark within reach
std::optional<int64_t> outline_pick(double x, double y, const std::vector<Ellipse>& ellipses, const std::vector<Mark>& marks,
                                    double mark_radius = 3.0);

// ---- the field's extrema drawn with the voids
std::string field_extrema_kind(const std::string& field);      // '' when the field has none
std::string extrema_text(const std::string& kind);
struct ExtremaItems {
    std::vector<Circle> regions;                 // single-stream regions: balls cut by the slice
    std::vector<Mark> points;                    // maxima within the smoothing of the slice
};
std::optional<ExtremaItems> extrema_items(const VoidCatalogue& c, const std::string& field, int axis, double position,
                                          std::array<int, 2> rest, std::array<double, 2> lo, std::array<double, 2> hi,
                                          double n0, double n1, double half, bool periodic);

// ---- texts
std::string ellipsoid_text(const VoidCatalogue& c, int64_t k);
std::string void_info(const VoidCatalogue& c, int64_t k, bool short_text = false);
std::string depth_text(double delta);                          // 'δ_min −0.761'
// the line of a chosen void (rich text): its number, radii of it (named) and its depth
std::string void_line(const VoidCatalogue& c, int64_t k, const std::vector<std::pair<std::string, double>>& radii);
std::string voids_applicable(const OutputSet* o);              // '' when lamina voids can find this output's voids
// the standard smoothing in Mpc: 10 cells of a 512^3 grid of the simulation's box (void_source.cc)
double standard_sigma(const OutputSet& o);
std::optional<times::Expected> search_time(int64_t n, double sigma_cells);
// the block size 'lamina voids' averages the grid over (void_source.cc) with plan_gb to plan with
int lamina_coarsening(int64_t n, double sigma_cells, std::optional<double> plan_gb);
// the memory it takes at the block size it chooses on this machine
std::optional<double> void_build_gb(int64_t n, double sigma_cells);

}  // namespace lamina::explore
