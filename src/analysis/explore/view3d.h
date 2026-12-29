// The Explore tab's 3D view, its Qt-free part: a camera over the box in Mpc, orthographic or
// perspective, the three orthogonal slice planes cut into quads a painter's algorithm orders exactly, the voids'
// outlines on the screen, the close-up window around one void.
#pragma once

#include <array>
#include <cstdint>
#include <cmath>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace lamina::view3d {

using V3 = std::array<double, 3>;
using V2 = std::array<double, 2>;
using M3 = std::array<V3, 3>;                // rows
using T9 = std::array<double, 9>;            // QTransform's (m11, m12, m13, m21, m22, m23, m31, m32, m33)

inline constexpr double kDefaultYaw = -35.0;        // degrees: a turn about the box's z axis ...
inline constexpr double kDefaultPitch = 25.0;       // ... and the camera raised above the xy plane
inline constexpr double kPitchLimit = 89.0;
inline constexpr double kTurnPerPixel = 0.4;        // degrees of turn per pixel dragged
inline constexpr double kFitMargin = 0.9;           // a fitted window fills this much of the view's shorter side
inline constexpr int kMaxTexture = 1024;            // a plane's texture is strided down to at most this a side
inline constexpr double kCloseUpRadii = 2.0;        // a close-up reaches this many void radii from its centre ...
inline constexpr double kCloseUpMinCells = 8;       // ... and at least this many cells ...
inline constexpr double kCloseUpFit = 1.2;          // ... and this much past the drawn shape (an ellipsoid's a)
inline constexpr double kPerspectiveFocal = 1.2;    // the focal length in view-heights (the shorter side)
inline constexpr double kDollyMin = 0.2;            // zooming in flies toward a point no nearer than this x span
inline constexpr double kNearEdge = 1e-3;           // a line is drawn up to this much of the eye's distance ahead

// the twelve edges of a box, as pairs of corner numbers (bit k of a corner = the high end along axis k)
std::vector<std::pair<int, int>> box_edges();
std::array<int, 2> rest_axes(int axis);
M3 rotation(double yaw, double pitch);       // world -> view: rows right, up, toward the viewer

struct Camera {
    V3 target{0, 0, 0};
    double scale = 1, yaw = kDefaultYaw, pitch = kDefaultPitch;
    int width = 800, height = 600;
    bool perspective = false;
    std::optional<std::pair<V3, V3>> bounds;        // the window drawn (zoom flies through it)

    M3 R() const { return rotation(yaw, pitch); }
    double focal() const { return kPerspectiveFocal * std::max(std::min(width, height), 1); }
    double distance() const;                 // the eye's distance from the target (inf: orthographic)
    V3 eye() const;
    V3 toward() const { return R()[2]; }
    std::array<std::array<double, 4>, 3> matrix() const;   // (X, Y, w) of (x, y, z, 1); pixel (X/w, Y/w)
    // world points -> screen pixels and depths (Mpc along the view, growing away, 0 at the target); perspective:
    // a point not in front of the eye is NaN
    std::pair<V2, double> project(const V3& p) const;
    int facing(int axis, double pos) const;
    V3 unproject(double x, double y) const;
    bool on_bounds(double x, double y) const;       // the line of sight through that pixel meets the bounds (none: it does)
    void turn(double dx, double dy);
    void pan(double dx, double dy);
    void zoom(double factor, std::optional<double> x = std::nullopt, std::optional<double> y = std::nullopt);
    void fit(const V3& lo, const V3& hi, double margin = kFitMargin);
};

std::array<V3, 8> box_corners(const V3& lo, const V3& hi);
std::set<int> hidden_edges(const Camera& cam, const V3& lo, const V3& hi);
std::optional<std::pair<V2, V2>> segment_on_screen(const Camera& cam, V3 a, V3 b);

// ---- the planes
struct Quad {
    int axis = 0;
    std::array<V3, 4> corners;
    V2 u{0, 0}, v{0, 0};
};
std::vector<Quad> plane_quads(const V3& lo, const V3& hi, const V3& pos, std::array<bool, 3> shown = {true, true, true});
struct Painted {
    bool sphere = false;
    int index = 0;
};
std::vector<Painted> paint_order(const std::vector<Quad>& quads, const std::vector<V3>& centres, const Camera& cam,
                                 const V3& pos, const V3& lo, const V3& hi);
std::array<double, 6> texture_map(int axis, double pos, V2 lo2, V2 hi2, int width, int height, const Camera& cam);
T9 plane_transform(const Camera& cam, const V3& origin, const V3& ex, const V3& ey);
T9 texture_transform(int axis, double pos, V2 lo2, V2 hi2, int width, int height, const Camera& cam);
std::array<double, 4> texture_rect(const Quad& q, V2 lo2, V2 hi2, int width, int height);
std::vector<std::array<V2, 2>> segments_on_screen(const std::vector<std::array<V2, 2>>& segs, const T9& t,
                                                  double width, double height);
std::vector<V2> screen_polygon(const T9& t, const std::array<double, 4>& rect, double width, double height);

// ---- the voids: drawn as centre + M u, |u| <= 1 (M = R I, or the semi-axes a >= b >= c as columns)
inline constexpr std::array<std::array<int, 2>, 3> kSections{{{0, 1}, {1, 2}, {0, 2}}};
M3 sphere_matrix(double r);
M3 ellipsoid_matrix(const V3& semi_axes, const M3& directions);     // direction i in row i
struct Ellipse {                             // x + cos t u + sin t v (pixels); NaN when none
    V2 x{NAN, NAN}, u{NAN, NAN}, v{NAN, NAN};
    bool ok() const { return std::isfinite(x[0]) && std::isfinite(u[0]) && std::isfinite(v[0]); }
};
std::pair<V2, V2> outline_axes(const Camera& cam, const M3& M);
std::pair<V2, V2> section_axes(const Camera& cam, const V3& A, const V3& B);
Ellipse outline_ellipse(const Camera& cam, const V3& centre, const M3& M);
Ellipse circle_image(const M3& M);           // the unit circle under a projective map (cos t, sin t, 1) -> screen
V2 circle_point(const M3& M, double t);
M3 texture_matrix(const T9& t);
struct Cut {                                 // plane_cuts: the ellipse (x, y) + L (cos t, sin t) in texture pixels
    double x = 0, y = 0;
    std::array<V2, 2> L;                     // rows of L: L[i] = (L_i0, L_i1); the point is (x + L00 c + L01 s, ...)
    int row = 0;
};
std::vector<std::optional<Ellipse>> cut_images(const T9& t, const std::vector<Cut>& cuts);
struct Arc {
    Ellipse e;
    double start = NAN, span = NAN;          // the near half: from s = start over the signed angle span
};
Arc section_arc(const Camera& cam, const V3& centre, const V3& A, const V3& B);
std::pair<std::vector<V2>, std::vector<V2>> section_points(const Camera& cam, const V3& centre, const V3& A,
                                                           const V3& B, int n = 48);
struct Outline {
    double cx = 0, cy = 0;
    V2 u, v;
    int row = 0;
};
std::optional<int> outline_at(const std::vector<Outline>& outlines, double x, double y);
std::vector<Cut> plane_cuts(const std::vector<V3>& centres, const std::vector<M3>& M, double box, int axis, double pos,
                            V2 lo2, V2 hi2, int width, int height, bool periodic = true);
std::vector<V3> nearest_images(const std::vector<V3>& centres, const V3& ref, double box);
std::vector<bool> in_window(const std::vector<V3>& centres, const std::vector<double>& radii, const V3& lo, const V3& hi);
std::pair<V3, V3> close_up_window(const V3& centre, double radius, double cell, double box, double reach = 0);

// ---- the planes' pixels
struct CellWindow {
    std::array<std::vector<int64_t>, 3> idx;  // per axis the cell indices, wrapped into 0..n-1
    V3 lo, hi;                                // the window snapped to whole cells (may reach past the box)
};
CellWindow cell_window(const V3& lo, const V3& hi, const V3& origin, const V3& cell, int64_t n);
double plane_position(int64_t index, double origin, double cell, double lo, double hi, double box);
int stride_for(int64_t n0, int64_t n1, int64_t limit = kMaxTexture);

// a symmetric 2 x 2's eigenvalues (ascending) and unit eigenvectors as columns (numpy.linalg.eigh's order)
std::pair<V2, std::array<V2, 2>> eigh2(double a, double b, double d);

}  // namespace lamina::view3d
