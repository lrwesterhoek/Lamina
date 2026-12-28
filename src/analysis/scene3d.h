// The shapes the 3D view's presets draw in and around the volume: translucent surfaces (walls, the voids' surfaces, glass
// spheres), and solid lines and balls. A scene is a list of triangles, lines and balls in the shown window; the volume is
// marched between the surfaces a ray meets, so that everything hides and tints what lies behind it. draw_cpu is the
// reference of the GPU's passes (src/app/scene_rhi.cc): the same steps in float32, every surface in its place.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "view3d.h"
#include "volume3d.h"

namespace lamina::explore::scene {

using view3d::V3;
using Rgba = std::array<uint8_t, 4>;             // straight colour and opacity

// (sent to the GPU as they are; places in Mpc from the window's low corner)
struct Corner {
    float x[3];
    uint8_t n[4];                                // the normal (-1..1 as 0..255); n[3]: 255 glass (seen at its rim), 0 a sheet
    uint8_t c[4];
};
struct Line {
    float a[3], b[3];
    uint8_t ca[4], cb[4];                        // at either end; ca[3]: the radius, in quarter pixels of the view
};
struct Ball {
    float x[3], r;
    uint8_t c[4];                                // c[3]: the strength of its glow
};
static_assert(sizeof(Corner) == 20 && sizeof(Line) == 32 && sizeof(Ball) == 20);

inline constexpr float kGlow = 2.8f;             // a ball's glow reaches this many of its radii

struct Mesh {
    std::vector<Corner> corners;
    std::vector<uint32_t> tri;
    int64_t triangles() const { return int64_t(tri.size() / 3); }
};

struct Scene {
    V3 lo{0, 0, 0}, hi{1, 1, 1};                 // the window
    Mesh mesh, quick;                            // quick: fewer triangles, drawn while turning (empty: the mesh)
    std::vector<Line> lines;
    std::vector<Ball> balls;
    double least_ball = 0;                       // a ball's smallest radius, in pixels of the view
    double fog = 0;                              // how far the far end fades into the background, 0 to 1
    std::string key;                             // what it is (pictures' keys)
    bool empty() const { return mesh.tri.empty() && lines.empty() && balls.empty(); }
    int64_t bytes() const;
};

// ---- building one
// a periodic box: the shapes' images in the window are added (side 0: none)
struct Periodic {
    V3 lo{0, 0, 0}, side{0, 0, 0};
};
Rgba rgba(int r, int g, int b, double opacity);
class Builder {
public:
    Builder(const V3& lo, const V3& hi, const Periodic& box);
    // triangles whose corners are x (3 Mpc each; a triangle's corners each at the image nearest its first), with normals
    // (3 each, -1..1), one colour; cut at the window's faces. 'glass': seen at its rim
    void surface(const std::vector<double>& x, const std::vector<float>& normal, const std::vector<uint32_t>& tri, Rgba colour,
                 bool glass = false);
    void surface(const std::vector<double>& x, const std::vector<float>& normal, const std::vector<uint32_t>& tri,
                 const std::vector<Rgba>& colours, bool glass = false);       // ... a colour for each corner
    void sphere(const V3& centre, double r, Rgba colour, bool glass = true);
    void line(const V3& a, const V3& b, Rgba at_a, Rgba at_b, double pixels);   // 'pixels': its radius
    void ball(const V3& centre, double r, Rgba colour);                   // colour[3]: the glow
    Scene done(int quick_triangles = 250000);
    Scene scene;

private:
    template <class F>
    void images(const double lo[3], const double hi[3], const F& fn) const;   // fn(shift) for each image near the window
    template <class C>
    void add(const std::vector<double>& x, const std::vector<float>& normal, const std::vector<uint32_t>& tri, const C& colour_of, bool glass);
    V3 lo_, hi_, size_;
    Periodic box_;
    bool blended_ = false;                       // a surface whose colour changes along it
};
// at most about 'most' triangles: corners within a cell of a grid joined; 'blended': also those of other colours
Mesh fewer(const Mesh& m, int64_t most, bool blended = false);

// values at the centres of a window's cells, C order; 'periodic': the window is the whole box, its faces joined
struct Values {
    std::vector<float> v;
    std::array<int64_t, 3> shape{0, 0, 0};
    V3 lo{0, 0, 0}, hi{1, 1, 1};
    bool periodic = true;
    V3 cell() const;
    double at(const V3& x) const;                // trilinear; without 'periodic' the edge cells' values go on
};
void smooth(Values& f, double sigma);            // a Gaussian of 'sigma' Mpc
// its surface at 'level': a corner in each cell between eight centres that it passes (surface nets), the normals along the
// values' slope
// ('alone': on the caller's thread, one of several at once)
void level_surface(const Values& f, double level, std::vector<double>& x, std::vector<float>& normal, std::vector<uint32_t>& tri,
                   bool alone = false);

// ---- drawing one
struct Volume {                                  // what raymarch_cpu takes; q null: no volume
    const uint8_t* q = nullptr;
    const std::vector<uint8_t>* occ = nullptr;
    const vol::MarchTable* table = nullptr;
};
// the camera as the passes need it, float32: a point P (Mpc from the window's corner) is at t = T . (P, 1) along its ray
// (the march's t), at X . (P, 1) / w across and Y . (P, 1) / w down the picture (pixels), w = W . (P, 1)
struct View {
    float X[4], Y[4], W[4], T[4];
    float q0[4], qx[4], qy[4];                   // the target plane's point under picture point (x, y): q0 + x qx + y qy
    float eye[4];                                // the eye; [3] = 1: perspective, else the rays' direction (unit, Mpc)
    float light[4];                              // toward the light; [3]: Mpc per pixel of the view at the target
    float fog[4];                                // t where the fog starts and is full, its strength; Mpc per picture pixel
    float back[4];                               // the background's colour; [3]: the balls' smallest radius, Mpc at the target
};
View view_of(const view3d::Camera& cam, const Scene& s, int width, int height, const std::array<float, 3>& background);
// the picture (height x width x 4 floats, premultiplied, row 0 the top). 'layers': the surfaces drawn per pixel, nearest
// first (0: all); 'p': march_params of the volume with this camera and picture size
std::vector<float> draw_cpu(const Scene& s, const Volume& v, const vol::MarchParams& p, const View& view, int width, int height,
                            bool quick = false, int layers = 0, vol::Progress* progress = nullptr);

}  // namespace lamina::explore::scene
