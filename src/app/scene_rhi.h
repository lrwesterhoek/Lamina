// The 3D presets' pictures on the GPU: the volume marched between translucent surfaces, lines and balls (scene3d.h), whose
// draw_cpu is the reference of these passes. volume_rhi.cc owns the GPU and the volume's textures.
#pragma once

#include <QImage>

#include <memory>
#include <stdexcept>

#include "../analysis/scene3d.h"

class QRhi;
class QRhiTexture;
class QRhiSampler;

namespace lamina::app {

struct GpuLost : std::runtime_error {            // a frame failed: the GPU is gone, not only the preset
    using std::runtime_error::runtime_error;
};

class ScenePass {
public:
    explicit ScenePass(QRhi* rhi);               // throws when the GPU cannot do it
    ~ScenePass();
    struct Volume {
        QRhiTexture *levels = nullptr, *blocks = nullptr, *colours = nullptr;
        QRhiSampler *linear = nullptr, *nearest = nullptr;
    };
    void set(std::shared_ptr<const explore::scene::Scene> scene);
    void drop_larger(int width, int height);     // give back its pictures' memory when they are larger than this
    void forget_volume();                        // the volume's textures are going
    // width x height pixels, premultiplied; 'layers': the most surfaces drawn per pixel, nearest first; 'quick': the
    // scene's coarser mesh
    QImage draw(const Volume& v, const explore::vol::MarchParams& p, const explore::scene::View& view, int width, int height,
                bool quick, int layers);
    int64_t held_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace lamina::app
