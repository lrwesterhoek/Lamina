// The Explore tab's 3D view: the box turned in 3D -- the map's field as a translucent volume
// (ray-marched: on the GPU through volume_rhi, else volume3d's raymarch_cpu, the same picture) or on three orthogonal
// planes, the voids at their true size, the box's edges, an axis triad and a scale bar. The mouse turns (left drag),
// moves (right or middle drag, shift) and zooms (wheel, pinch) it. The pictures are drawn on another thread
// (view3d_painter.h): the widget shows the last one until the next is ready, and adds the texts.
#pragma once

#include <QImage>
#include <QPainter>
#include <QTimer>
#include <QWidget>

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../analysis/explore/scene3d.h"
#include "../analysis/explore/view3d.h"
#include "../analysis/explore/volume3d.h"
#include "view3d_draw.h"
#include "view3d_painter.h"

namespace lamina::app {

struct Transfer3D {                          // what the volume's colours and opacities are made from (explore::vol::transfer)
    double lo = 0, hi = 1, opacity = explore::vol::kDefaultOpacity;
    std::string cmap = "viridis";
    bool symmetric = false;
    double gamma = explore::vol::kDefaultGamma;
    std::vector<explore::vol::Shell> shells;
    bool shade = false;                      // lit by the gradient
    std::vector<std::array<uint8_t, 3>> colours;     // a preset's (256), in place of cmap
    bool operator==(const Transfer3D& o) const;
};

class View3D : public QWidget {
public:
    View3D();
    ~View3D() override;

    std::function<void(double, double)> on_hover;     // (-1, -1): the mouse left
    std::function<void(double, double)> on_click, on_double;
    std::function<void()> on_drawn_by;                 // drawn_by() or gpu_note() is another

    v3::Camera cam;
    std::string style = "volume";            // or "planes"
    std::optional<int> selected, hover_row;
    bool focus = false;                      // a close-up: the other voids dim
    double plane_opacity = 0.9;
    QString message = "Choose an output on the left";
    QString unit = "Mpc";                    // of the lengths ("cells": an output without a box size)
    struct ShellKey {
        QString head;
        std::vector<std::pair<QColor, QString>> items;
    };
    std::optional<ShellKey> shell_key;
    double save_ratio = 0;                   // Save image: the picture's pixels per widget pixel while drawn

    void set_volume(std::shared_ptr<const explore::vol::Prepared> p, const v3::V3& lo, const v3::V3& hi);
    std::shared_ptr<const explore::vol::Prepared> volume() const { return prep_; }
    void set_transfer(const Transfer3D& t);
    const std::optional<Transfer3D>& transfer() const { return tf_; }
    // the contour shells' surfaces (null: none); compared by their key
    void set_surfaces(std::shared_ptr<const explore::vol::Surfaces> s);
    const std::shared_ptr<const explore::vol::Surfaces>& surfaces() const { return surfaces_; }
    // a preset's shapes, drawn in and around the volume (null: none)
    void set_shapes(std::shared_ptr<const explore::scene::Scene> s);
    const std::shared_ptr<const explore::scene::Scene>& shapes() const { return shapes_; }
    void set_scene(std::array<std::shared_ptr<Plane3D>, 3> planes, const v3::V3& lo, const v3::V3& hi);
    const std::array<std::shared_ptr<Plane3D>, 3>& planes() const { return planes_; }
    void set_voids(std::optional<Voids3D> v);
    const std::shared_ptr<const Voids3D>& voids() const { return voids_; }
    void set_perspective(bool on);
    bool has_window() const { return has_window_; }
    v3::V3 lo() const { return lo_; }
    v3::V3 hi() const { return hi_; }
    void fit();
    void fit(const v3::V3& lo, const v3::V3& hi);
    void reset_view();
    static constexpr int kFlight = 320;      // ms
    void fly_to(const v3::V3& lo, const v3::V3& hi, int ms = kFlight);
    std::optional<int> void_at(double x, double y) const;                  // (or a preset's cluster) under the mouse
    const auto& outlines() const { return frame_.placed.outlines; }        // ... over a volume
    struct PlanePoint {
        int axis = 0;
        v3::V3 xyz{0, 0, 0};
        double value = 0;
    };
    std::optional<PlanePoint> point_at(double x, double y) const;
    std::optional<std::pair<int, QPointF>> plane_at(double x, double y) const;     // the plane in front there, and where on its texture

    // how the volume is drawn: "GPU (Metal, Apple M2)" or "CPU (why)" ("" before it has been looked for); the last
    // settled volume's cost
    std::string drawn_by() const;
    std::string gpu_note() const;            // why the processor draws it ("": it does not, as far as is known)
    double last_volume_ms() const { return last_volume_ms_; }
    bool settled() const;                    // the settled picture of the view as it stands is up
    int64_t gpu_bytes() const;
    int64_t drop();                          // what the GPU keeps of the last volume given back; bytes freed
    void warm(bool presets);                 // the GPU made ready before it is needed (quietly, on the drawing thread)
    // a file's picture: the view as it stands, drawn by what this returns (on any thread) at k pixels per widget pixel
    std::function<QImage()> picture_of(double k);

protected:
    void paintEvent(QPaintEvent*) override;
    void mousePressEvent(QMouseEvent* e) override;
    void mouseMoveEvent(QMouseEvent* e) override;
    void mouseReleaseEvent(QMouseEvent* e) override;
    void mouseDoubleClickEvent(QMouseEvent* e) override;
    void wheelEvent(QWheelEvent* e) override;
    bool event(QEvent* e) override;
    void leaveEvent(QEvent* e) override;
    void resizeEvent(QResizeEvent* e) override;

private:
    bool there() const;                      // something to draw (else the message)
    void sized();
    void make_table();
    void moved();
    void interacting();
    void zoom_at(double factor, const QPointF& pointer);     // what is under the pointer comes nearer; beside the box: nothing
    double ratio() const;
    double sharp_ratio() const;
    std::string view_key() const;
    std::string marks_key() const;
    Look3D look() const;
    Ask3D asked() const;
    void ask();
    void drawn(Frame3D f);
    Painter3D& painter();
    // the texts over the picture and all that they say (a file's are drawn on another thread)
    struct Texts {
        double w = 1, h = 1;                     // of the widget
        bool volume = true, has_window = false;
        std::optional<int> selected;
        std::shared_ptr<const Voids3D> voids;
        std::optional<ShellKey> key;
        QString unit;
        v3::V3 lo{0, 0, 0}, hi{1, 1, 1};
        double line = 1;

        void draw(QPainter& p, const v3::Camera& c, const Placed3D& at) const;
        void label(QPainter& p, const Placed3D& at) const;
        void triad(QPainter& p, const v3::Camera& c) const;
        void scale(QPainter& p, const v3::Camera& c) const;
        void shells(QPainter& p) const;
    };
    Texts texts() const;

    std::shared_ptr<const explore::vol::Prepared> prep_;
    std::optional<Transfer3D> tf_;
    std::shared_ptr<const explore::vol::Surfaces> surfaces_;
    std::shared_ptr<const explore::scene::Scene> shapes_;
    std::shared_ptr<const explore::vol::MarchTable> table_;
    int tf_serial_ = 0, marks_serial_ = 0;       // counted up by every change of the volume's look; of what lies over it
    std::array<std::shared_ptr<Plane3D>, 3> planes_;
    std::shared_ptr<const Voids3D> voids_;
    v3::V3 lo_{0, 0, 0}, hi_{1, 1, 1};
    bool has_window_ = false;

    bool fast_ = false;
    QTimer settle_, anim_;
    double anim_t_ = 0;
    v3::V3 anim_t0_{}, anim_t1_{};
    double anim_s0_ = 1, anim_s1_ = 1;
    std::optional<QPointF> press_, last_;
    bool moved_ = false;

    Frame3D frame_;                              // the picture on the screen
    std::string asked_;                          // the last one asked for
    double last_volume_ms_ = 0;
    std::shared_ptr<Painter3D> painter_;         // (last: it ends before what it was handed goes, but for a file it draws)
};

}  // namespace lamina::app
