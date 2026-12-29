// The first look at a map that takes a while: a stack's plane block-averaged, a grid's coarse copy, a zoom at few points.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>

#include <boost/json.hpp>

class QTimer;

namespace lamina::app {

class ExploreControls;
class MapWorker;
struct MapRequest;
struct MapResult;
struct ZoomShot;

class MapPreviews {
public:
    explicit MapPreviews(ExploreControls& controls);
    ~MapPreviews();
    void build();                                 // the worker and its timer
    boost::json::object dump() const;

    void preview(const MapRequest& q);
    void zoom_look(std::shared_ptr<const ZoomShot> z);
    bool preview_stays(const MapResult& r, uint64_t serial) const;
    bool full_drawn(const MapResult& r);
    void preview_gone() { previewing_ = false; }
    void look_gone() { look_.reset(); }

    bool previewing() const { return previewing_; }
    bool map_preview() const { return previewing_ && !look_; }
    bool coarse_shown() const { return previewing_ && preview_map_; }     // a grid map's coarse copy is on screen
    std::shared_ptr<MapResult> pointed_at() const;                        // what a click or a drag is on

private:
    struct StackShown {
        std::string key;                          // scroll_key: what the pictures of one scroll share
        int64_t k = 0;                            // the stack's plane
        bool full = false;                        // the plane itself (else its preview)
    };
    // a stack's quick preview: a plane not made ahead yet is drawn at once from a
    // block-averaged copy (kStackPreviewSide a side, the last map's colours) by a worker of its own, while the full one
    // is made; scrolling, a picture goes on screen only if it is no farther from the plane asked for last than the one
    // shown (stack_draws), so the map moves steadily towards the slider and never back
    void stack_preview(const MapRequest& q);
    bool stack_draws(const MapRequest& q, bool full) const;
    void grid_preview(const MapRequest& q);
    void grid_preview_drawn(std::shared_ptr<MapResult> r);
    void preview_drawn(std::shared_ptr<MapResult> r, uint64_t serial);
    void zoom_look_drawn(std::shared_ptr<MapResult> r);

    ExploreControls& c_;
    std::atomic<uint64_t> coarse_for_{0};         // the map the preview worker last made a coarse one for
    std::unique_ptr<MapWorker> preview_worker_;
    static constexpr int kLateLookMs = 150;
    QTimer* late_look_ = nullptr;                 // a map not there by then: its coarse copy after all (late_for_)
    std::shared_ptr<MapRequest> late_for_;
    std::optional<StackShown> stack_want_, stack_drawn_;
    std::optional<std::tuple<std::string, double, double>> stack_range_;   // the last stack map's colours (range key)
    bool previewing_ = false;                     // a preview is on screen (no values, Save or zoom until the plane)
    uint64_t preview_serial_ = 0;                 // ... of this map
    std::shared_ptr<const MapRequest> preview_map_;       // ... which is this one (null: a stack's plane, a zoom)
    int64_t coarse_n_ = 0;                        // ... a grid map's coarse copy: its cells a side (0: a stack's)
    std::shared_ptr<MapResult> look_;             // a zoom's first look, on screen
};

}  // namespace lamina::app
