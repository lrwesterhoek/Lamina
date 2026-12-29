// The 3D view's pictures, drawn on a thread of their own: the window's thread asks for the view as it stands, keeps
// showing the last picture, and is handed the next one when it is ready. All use of the GPU (volume_rhi.h, whose objects
// belong to one thread) happens on this thread, and so do the CPU's ray-march and the lines and planes over it. The
// newest ask wins: a settled picture on its way stops as soon as the view moves, a turning one is short and is ended.
// Before the settled picture of a view a coarser one comes, wherever the settled one is not there at once.
#pragma once

#include <QImage>

#include <array>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "../analysis/explore/scene3d.h"
#include "../analysis/explore/volume3d.h"
#include "view3d_draw.h"

class QObject;

namespace lamina::app {

class VolumeGpu;

// a view asked for
struct Ask3D {
    Look3D look;                                               // look.fast: a turning picture
    std::string view;                                          // names all that the volume's picture depends on
    std::string marks;                                         // ... and what is drawn over it
    std::shared_ptr<const explore::vol::Prepared> prep;        // the volume (null: the planes, or nothing)
    std::shared_ptr<const explore::vol::MarchTable> table;
    std::shared_ptr<const explore::vol::Surfaces> surfaces;
    std::shared_ptr<const explore::scene::Scene> shapes;
    bool shade = false;
    double sharp = 1, cpu_sharp = 1;                           // the settled picture's pixels per widget pixel (GPU, CPU)
};

struct Frame3D {
    QImage img;                                                // the view in device pixels, all but its texts
    Look3D look;                                               // as it was drawn: its camera
    Placed3D placed;
    std::string view, marks;
    const void* prep = nullptr;
    bool settled = false;
    double ms = 0;                                             // the volume's drawing
};

class Painter3D {
public:
    // 'frame' and 'changed' (how() is another) are called on the thread of 'to'
    Painter3D(QObject* to, std::function<void(Frame3D)> frame, std::function<void()> changed);
    ~Painter3D();                                              // what runs is stopped, the GPU let go
    Painter3D(const Painter3D&) = delete;
    Painter3D& operator=(const Painter3D&) = delete;

    void ask(Ask3D a);
    // the volume's settled picture for a file, waited for on any thread (after prepare() on the window's); then the room of
    // pictures larger than keep_w x keep_h given back
    QImage picture_now(Ask3D a, int keep_w, int keep_h);
    void prepare();
    void left();                                               // the widget goes: nothing is told to it any more
    void warm(bool presets);                                   // the GPU found and its shaders compiled, before they are needed
    void drop();                                               // no volume is shown: its memory back

    struct How {
        bool known = false;                                    // looked for yet
        std::string gpu;                                       // "Metal, Apple M2"; "": none
        std::string why;                                       // why the processor draws ("": it does not)
        int64_t bytes = 0;                                     // held on the GPU
        std::string ready;                                     // the volume that is all there
    };
    How how() const;

private:
    struct Now;
    struct Impl;
    std::unique_ptr<Impl> d;
    bool prepared_ = false;
};

}  // namespace lamina::app
