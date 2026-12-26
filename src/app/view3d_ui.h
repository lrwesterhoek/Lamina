// The Explore tab's 3D view (explore_3d.py's View3D): the box turned in 3D -- the map's field as a translucent volume
// (ray-marched: on the GPU through volume_rhi, else volume3d's raymarch_cpu, the same picture) or on three orthogonal
// planes, the voids at their true size, the box's edges, an axis triad and a scale bar. The mouse turns (left drag),
// moves (right or middle drag, shift) and zooms (wheel) it.
#pragma once

#include <QImage>
#include <QPainter>
#include <QTimer>
#include <QWidget>

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../analysis/scene3d.h"
#include "../analysis/view3d.h"
#include "../analysis/volume3d.h"

namespace lamina::app {

namespace v3 = view3d;

// a plane of the scene (planes3d's entry): its colours as a texture (columns along its first remaining axis, rows
// along the second downward), the values under each texel, where it lies
struct Plane3D {
    QImage img;
    std::vector<double> values;              // (w, h): values[col * h + (h - 1 - row)] under texel (col, row)
    int vw = 0, vh = 0;
    v3::V2 lo2{0, 0}, hi2{0, 0};
    double pos = 0;
    int stride = 1;
    // the map's contour lines on it, in texture pixels: per level its polylines, opaque colour, width and dash (the
    // map's styles: choices 8-9)
    struct Level {
        QColor colour;
        double width = 1.0;
        bool dashed = false;
        std::vector<std::vector<v3::V2>> polylines;
    };
    std::vector<Level> lines;
};

struct Voids3D {
    std::vector<v3::V3> centres;             // Mpc
    std::vector<v3::M3> M;                   // shapes: centre + M u, |u| <= 1
    std::vector<int> rows;                   // catalogue rows
    std::vector<std::string> labels;
    std::optional<std::vector<double>> r_eff;   // dashed spheres
    double box = 0;
    bool periodic = true;
};

struct Transfer3D {                          // volume3d.transfer's inputs
    double lo = 0, hi = 1, opacity = explore::vol::kDefaultOpacity;
    std::string cmap = "viridis";
    bool symmetric = false;
    double gamma = explore::vol::kDefaultGamma;
    std::vector<explore::vol::Shell> shells;
    bool shade = false;                      // choice 47
    std::vector<std::array<uint8_t, 3>> colours;     // a preset's (256), in place of cmap
    bool operator==(const Transfer3D& o) const;
};

struct Cut3D {                               // where a void cuts a plane (texture pixels), its screen ellipse in perspective
    v3::Cut c;
    bool dashed = false;
    std::optional<v3::Ellipse> screen;
};

class View3D : public QWidget {
public:
    View3D();
    ~View3D() override;

    std::function<void(double, double)> on_hover;     // (-1, -1): the mouse left
    std::function<void(double, double)> on_click, on_double;
    std::function<void()> on_volume_drawn;             // a settled volume picture is up (tests, the status line)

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
    // the contour shells' surfaces (choices 49-51; null: none); compared by their key
    void set_surfaces(std::shared_ptr<const explore::vol::Surfaces> s);
    const std::shared_ptr<const explore::vol::Surfaces>& surfaces() const { return surfaces_; }
    // a preset's shapes, drawn in and around the volume (null: none)
    void set_shapes(std::shared_ptr<const explore::scene::Scene> s);
    const std::shared_ptr<const explore::scene::Scene>& shapes() const { return shapes_; }
    void set_scene(std::array<std::shared_ptr<Plane3D>, 3> planes, const v3::V3& lo, const v3::V3& hi);
    const std::array<std::shared_ptr<Plane3D>, 3>& planes() const { return planes_; }
    void set_voids(std::optional<Voids3D> v);
    const std::optional<Voids3D>& voids() const { return voids_; }
    void set_perspective(bool on);
    bool has_window() const { return has_window_; }
    v3::V3 lo() const { return lo_; }
    v3::V3 hi() const { return hi_; }
    bool crowded() const;
    void fit();
    void fit(const v3::V3& lo, const v3::V3& hi);
    void reset_view();
    void fly_to(const v3::V3& lo, const v3::V3& hi, int ms = 320);
    std::optional<int> sphere_at(double x, double y) const;
    struct PlanePoint {
        int axis = 0;
        v3::V3 xyz{0, 0, 0};
        double value = 0;
    };
    std::optional<PlanePoint> point_at(double x, double y) const;

    // how the volume is drawn: "GPU (Metal, Apple M2)" or "CPU (why)"; the last pictures' costs
    std::string drawn_by() const;
    std::string gpu_note() const { return gpu_note_; }
    double last_volume_ms() const { return last_volume_ms_; }
    double last_turn_ms() const { return last_turn_ms_; }
    bool volume_settled() const;             // the settled picture of the view as it stands is up
    int64_t gpu_bytes() const;
    QImage render_at(double k);              // the widget drawn offscreen at k pixels per widget pixel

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
    struct Screen;                           // the voids on the screen this picture
    void sized();
    void make_table();
    void interacting();
    double ratio() const;
    double sharp_ratio() const;
    std::string view_key() const;
    void draw_volume(QPainter& p);
    QImage gpu_picture(bool& pending);
    QImage quick_picture();
    void start_job(const std::string& key, double ratio);
    void stop_job();
    void upload_tick();
    void gpu_failed(const std::string& why);
    void cpu_draws(const std::string& why);
    void draw_quad(QPainter& p, const v3::Quad& q, const std::array<QTransform, 3>& T,
                   const std::array<std::vector<Cut3D>, 3>& cuts);
    void draw_lines(QPainter& p, const Plane3D& pl, const QRectF& rect, const QTransform& T);
    void draw_void(QPainter& p, size_t k, const Screen& s);
    void draw_reff(QPainter& p, size_t k, const Screen& s, const QColor& colour);
    void draw_sections(QPainter& p, size_t k, const Screen& s, const QColor& colour, std::vector<int> which,
                       int near_alpha = 210, int far_alpha = 70);
    void draw_xray(QPainter& p, const Screen& s);
    void draw_edges(QPainter& p, const std::array<v3::V3, 8>& corners, const std::set<int>& hidden, bool behind);
    void draw_label(QPainter& p);
    void draw_triad(QPainter& p);
    void draw_scale(QPainter& p);
    void draw_shell_key(QPainter& p);

    std::shared_ptr<const explore::vol::Prepared> prep_;
    std::optional<Transfer3D> tf_;
    std::shared_ptr<const explore::vol::Surfaces> surfaces_;
    std::shared_ptr<const explore::scene::Scene> shapes_;
    explore::vol::MarchTable table_;
    int tf_serial_ = 0;
    std::array<std::shared_ptr<Plane3D>, 3> planes_;
    std::optional<Voids3D> voids_;
    v3::V3 lo_{0, 0, 0}, hi_{1, 1, 1};
    bool has_window_ = false;

    bool fast_ = false;
    QTimer settle_, upload_, anim_;
    double anim_t_ = 0;
    v3::V3 anim_t0_{}, anim_t1_{};
    double anim_s0_ = 1, anim_s1_ = 1;
    std::optional<QPointF> press_, last_;
    bool moved_ = false;
    std::vector<v3::Outline> outlines_;
    struct Drawn {
        int axis;
        QTransform T;
        QRectF rect;
    };
    std::vector<Drawn> drawn_;

    // pictures: the GPU's, the quick (coarse cube) one and the CPU's settled one, each with its key
    std::string gpu_note_;
    std::string gpu_key_;
    QImage gpu_pic_;
    double turn_scale_ = 0.5;
    double last_volume_ms_ = 0, last_turn_ms_ = 0;
    std::pair<std::shared_ptr<const explore::scene::Scene>, std::string> not_on_gpu_;       // shapes the GPU could not draw, and why
    const void* timed_ = nullptr;                // the shapes whose frames are timed (not the first)
    bool sharp_fits_ = false;                    // a preset's settled picture is quick at twice the screen's pixels
    std::string quick_key_;
    QImage quick_pic_;
    std::shared_ptr<const std::vector<uint8_t>> quick_occ_, fine_occ_;
    const void* occ_of_ = nullptr;
    std::string sharp_key_;
    QImage sharp_pic_;
    struct Job;
    std::shared_ptr<Job> job_;
};

}  // namespace lamina::app
