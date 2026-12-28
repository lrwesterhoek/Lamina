// The 3D view's volume drawn on the GPU through Qt's RHI (Metal on macOS, Vulkan or OpenGL elsewhere): a ray-march
// of the levels (choice 46): one sample per smallest cell length along each ray, the level interpolated trilinearly
// and only then given its colour, each sample's opacity from its own path length, blocks holding only transparent
// levels skipped exactly, an optional gradient shading (choice 47). Rendered offscreen and read back as a QImage the
// 3D view paints its outlines over (volume_gl.py's role; volume3d's raymarch_cpu is the reference it is tested on).
#pragma once

#include <QImage>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../analysis/scene3d.h"
#include "../analysis/volume3d.h"

namespace lamina::app {

struct PresetFailed : std::runtime_error {       // the GPU cannot draw the preset, but volumes as before
    using std::runtime_error::runtime_error;
};

class VolumeGpu {
public:
    ~VolumeGpu();
    // the one renderer, made on first use; null when there is no GPU here (why_not() says why). It belongs to the thread
    // that made it (the 3D view's, view3d_painter.h): that one alone uses it, and lets it go.
    // LAMINA_RHI=metal|vulkan|opengl picks a backend, =none turns the GPU off
    static VolumeGpu* get();
    static void prepare();                   // on the GUI thread, before the first get(): what only that thread may make
    static bool built();                     // false: a build without the RHI, which has none on any machine
    static std::string why_not();
    static void give_up(const std::string& why);   // it failed mid-way: QPainter from now on
    static void let_go();                    // freed, by the thread that made it
    static void shut();                      // free everything (the app closes), on the GUI thread

    std::string backend() const;             // "Metal", "Vulkan", "OpenGL"
    std::string device() const;
    int64_t max_side() const;
    bool fits(const std::array<int64_t, 3>& shape) const;
    // put a prepared cube on the GPU: its levels (with a valid-cell channel when it has level 0), its blocks and,
    // 64 cells a side and more, its half for turning. The blocks and the half are made on a thread; the levels go
    // up in slabs, upload_step at a time, the half as soon as it is made: it is drawn while the rest is on its way
    void begin_upload(std::shared_ptr<const explore::vol::Prepared> p);
    bool upload_step(double budget_s = 0.03);      // true when all of it is there
    bool ready(const std::string& key, bool half = false) const;       // the cube, or its half, can be drawn
    std::string key() const;
    void forget();
    int64_t held_bytes() const;
    void set_table(const explore::vol::MarchTable& t);
    void set_surfaces(const explore::vol::Surfaces& s);     // choice 49-50: the shells' surfaces and their region
    // the picture of the cube on the GPU as 'cam' sees it: width x height pixels, premultiplied RGBA; 'half' the
    // half cube when it is there (while turning). The numbers used are left in last_params(). With 'stop' it is drawn
    // in strips, the same picture, and given up (vol::Cancelled) between two of them once 'stop' is raised
    QImage render(const view3d::Camera& cam, const view3d::V3& lo, const view3d::V3& hi, int width, int height,
                  bool half = false, bool shade = false, bool jitter = false, const std::atomic<bool>* stop = nullptr);
    // the same volume between a preset's shapes (scene3d.h), faded toward 'background' by the scene's fog; 'quick': the
    // coarser shapes and few layers, while turning
    void set_scene(std::shared_ptr<const explore::scene::Scene> s);
    QImage render_scene(const view3d::Camera& cam, const view3d::V3& lo, const view3d::V3& hi, int width, int height, bool half,
                        bool shade, bool jitter, const std::array<float, 3>& background, bool quick, int layers = 0,
                        const std::atomic<bool>* stop = nullptr);
    bool warm_scene();                       // compile one more of the presets' shaders; false: all are there
    void shrink_scene(int width, int height);      // give back the room of a saved picture larger than this
    const explore::vol::MarchParams& last_params() const;
    double last_ms() const;
    // the CPU's copies the GPU's were made from (tests compare raymarch_cpu on them): levels and blocks
    const std::vector<uint8_t>* levels_of(bool half) const;
    const std::vector<uint8_t>* blocks_of(bool half) const;
    std::array<int64_t, 3> shape_of(bool half) const;

private:
    VolumeGpu();
    struct Impl;
    std::unique_ptr<Impl> d;
};

// lamina-app --volume-check FILE.json (tests/py_lamina_volume3d_test.py): {cubes: [{q: FILE (uint8 levels), shape,
// levels (256 values), range, opacity, colours (256 [r, g, b]), lo, hi, views: [{cam, width, height, half, shade,
// jitter, strips, out}]}]}: each view drawn on the GPU and by raymarch_cpu ('strips': also in strips, one of them given up
// half-way, each picture then the same bytes); prints the backend and per view the largest and
// mean difference (0..255 a channel), the share over 2 and over 24 (a ray's first or last sample can fall on either
// side of a face: one sample more or less) and both pictures' times; 'out' gets the GPU's RGBA8 and out.cpu the CPU's floats
int volume_check(const std::string& path);

}  // namespace lamina::app
