// The Explore map's voids without Qt (tests/reference/gui/grids.py's void outlines and tests/reference/gui/explore_voids.py's catalogue
// handling): a 'lamina voids --json' catalogue read as the map uses it, the ellipsoids drawn at half the depth (the one
// place their size is computed), the ellipsoid sample, where spheres and ellipsoids cut the shown slice (image pixels
// and a saved figure's Mpc frame), the centres' marks, picking an outline, the field extrema drawn with them and the
// inspector's texts.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include "explore_data.h"
#include "run_times.h"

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
    std::vector<bool> shown;                     // the spheres' sample: the distinct voids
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
// The catalogue from lamina's JSON (explore_voids._voids_done); throws std::invalid_argument (kUnreadable) on a malformed one
VoidCatalogue read_catalogue(const boost::json::object& j);
// '' when the catalogue lies in the map's frame (its lo corner and box), else kOtherBox: no outlines are drawn
std::string frame_mismatch(const VoidCatalogue& c, const OutputSet& o);
DrawnEllipsoids drawn_ellipsoids(const boost::json::object& res);
constexpr double kEllMaxAxisRatio = 10.0;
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
struct Cut {                                     // view3d.plane_cuts: the cut is (x, y) + L (cos t, sin t)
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

// the voids to draw (explore_voids._void_set): rows in the Sizes range, the shape chosen, the dashed radii if ticked
struct VoidSet {
    std::vector<int64_t> rows;
    std::vector<Vec3> centres;
    double box = 0, cell = 0;
    std::string shape = "ellipsoid";             // 'ellipsoid' | 'sphere' | 'largest'
    bool periodic = true;
    std::vector<double> r_v;                     // the spheres' radii (sphere_radii)
    std::vector<Mat3> M;
    std::vector<Vec3> reach;                     // how far each ellipsoid reaches along each axis
    std::optional<std::vector<double>> other;    // the dashed outline's radii
};
// the spheres of a shape: of R_v, or of the largest voids; and what their radius is called
const std::vector<double>& sphere_radii(const VoidCatalogue& c, bool largest);
std::string sphere_name(const VoidCatalogue& c, bool largest);
// the rows drawn whose radius ('_r_ell', '_r_v' or 'largest') lies in [lo, hi] (0 = no bound)
std::vector<int64_t> void_rows(const VoidCatalogue& c, const std::string& radius, double lo, double hi);
VoidSet void_set(const VoidCatalogue& c, const std::vector<int64_t>& rows, const std::string& shape, bool dashed);

struct Overlay {
    std::vector<Circle> circles, dashed;
    std::vector<Ellipse> ellipses;
    std::vector<Mark> marks;
};
Overlay void_overlay(const VoidSet* v, int axis, double position, std::array<int, 2> rest, std::array<double, 2> lo,
                     std::array<double, 2> hi, double n0, double n1, double half, bool periodic = true);
// the same in a saved figure's DATA frame (imshow extent, y up): circles (u, v, r, r, k), ellipses' angle counter-clockwise
Overlay void_overlay_mpc(const VoidSet* v, int axis, double position, std::array<int, 2> rest,
                         std::array<double, 2> lo, std::array<double, 2> hi, double half, bool periodic = true);
// an ellipse in axes scaled by k0 along x and k1 along y: (rx', ry', angle')
std::array<double, 3> scale_ellipse(double rx, double ry, double angle, double k0, double k1);
// the catalogue row under image position (x, y): the smallest outline holding it, else the nearest mark within reach
std::optional<int64_t> outline_pick(double x, double y, const std::vector<Circle>& circles,
                                    const std::vector<Ellipse>& ellipses, const std::vector<Mark>& marks,
                                    double mark_radius = 3.0);
std::optional<int64_t> void_at(const std::vector<Circle>& circles, double x, double y);

// ---- the field's extrema drawn with the voids (explore_voids.FIELD_EXTREMA)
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
// the line of a chosen void (rich text): its number, the radii it is drawn with (named; or as void_set) and its depth
std::string void_line(const VoidCatalogue& c, int64_t k, const std::vector<std::pair<std::string, double>>& radii);
std::string void_line(const VoidCatalogue& c, int64_t k, const std::string& shape, bool dashed);
std::string voids_applicable(const OutputSet* o);              // '' when lamina voids can find this output's voids
// the standard smoothing in Mpc: 10 cells of a 512^3 grid of the simulation's box (void_source.cc)
double standard_sigma(const OutputSet& o);
std::optional<times::Expected> search_time(int64_t n, double sigma_cells);
// the block size 'lamina voids' averages the grid over (void_source.cc) with plan_gb to plan with
int lamina_coarsening(int64_t n, double sigma_cells, std::optional<double> plan_gb);
// the memory it takes at the block size it chooses on this machine
std::optional<double> void_build_gb(int64_t n, double sigma_cells);

}  // namespace lamina::explore
