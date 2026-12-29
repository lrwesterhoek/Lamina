// The Explore tab at rest: the maps that one more click is likely to ask for, the overlays and the whole grids, made ahead.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

class QLabel;
class QTimer;

namespace lamina::app {

class ExploreControls;
class FullLoader;
class KeptMaps;
class RangeWorker;
class StackAhead;
class WrapRow;
struct MapRequest;
struct MapResult;

class MapsAhead {
public:
    explicit MapsAhead(ExploreControls& controls);
    ~MapsAhead();
    void build(WrapRow* row);                     // the workers, and the loads' note beside the thickness
    void dump(boost::json::object& d) const;

    // the maps that one more click asks for, and the neighbouring planes of a stack or slice
    void look_ahead();
    void neighbours_ahead(const MapResult& r);
    void slice_went(int way) { slice_step_ = way; }
    StackAhead& planes() const { return *planes_; }
    const std::shared_ptr<KeptMaps>& kept_maps() const { return kept_maps_; }

    // the whole cube's range of a map shown in colours for now
    void range_wanted(const MapRequest& q);
    void range_turns_to(const MapRequest& q);

    // the map's whole grid loaded in the background, then the output's others
    void maybe_load_full(const MapRequest& q);
    void preload_next();
    bool loads_idle() const;
    void forget_preloads();
    void end_loads();

    void overlays_soon(int ms);                   // the voids and critical points found ahead, this long from now

private:
    // the maps that one more click is likely to ask for after 'q': its axes, fields, components, redshifts, smoothings;
    // made on the quiet thread once the view has rested (quiet_work.h)
    std::vector<MapRequest> next_maps(const MapRequest& q) const;
    std::optional<MapRequest> in_field(const MapRequest& q, const std::string& name, const std::string* component) const;
    void load_note();
    void provisional_found(bool ok);
    void overlays_ahead();

    ExploreControls& c_;
    std::unique_ptr<FullLoader> loader_;
    QLabel* load_note_ = nullptr;                 // '... planes loading… N%' beside the thickness
    QTimer* overlays_ahead_ = nullptr;
    std::unique_ptr<RangeWorker> range_now_;      // the range of the map shown in colours for now (provisional)
    std::unique_ptr<StackAhead> planes_;          // a stack's neighbouring planes made in the background
    std::shared_ptr<KeptMaps> kept_maps_;         // the maps finished last and those made ahead (next_maps)
    int slice_step_ = 1;                          // the way the slice was last stepped
    std::shared_ptr<const MapRequest> ahead_of_;  // the map whose next ones are made ahead ...
    bool stepped_ = false;                        // ... the next slice of the one before it
};

}  // namespace lamina::app
