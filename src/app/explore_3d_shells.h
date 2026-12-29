// A close-up's contour shells and the worker that finds them.
#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/view3d.h"
#include "../analysis/explore/volume3d.h"
#include "explore_3d_ui.h"
#include "text.h"

namespace lamina::app {

// what the shells of a volume, or of a void's close-up, are found from
struct ShellAsk {
    std::shared_ptr<const explore::vol::Prepared> prep;
    std::string field, side, cmap;
    bool log = false;
    double lo = 0;                               // the transfer function's low end
    int detail = 0;
    std::optional<std::pair<view3d::V3, double>> close;      // a close-up's void: its centre and smallest radius
    std::string of() const {                     // ... of which volume and void
        std::string k = prep->key + "|" + std::to_string(reinterpret_cast<uintptr_t>(prep.get())) + "|" + side;
        if (close) k += "|" + fmt("%.9g", close->first[0]) + "|" + fmt("%.9g", close->first[1]) + "|" + fmt("%.9g", close->first[2]) + "|" + fmt("%.9g", close->second);
        return k;
    }
    std::string key() const { return of() + "|" + field + "|" + cmap + (log ? "|log|" : "|lin|") + fmt("%.17g", lo) + "|" + std::to_string(detail); }
};

// what a close-up's shells take, kept for the volume and the void they are of
struct ShellCache {
    std::string of;
    std::optional<double> edge;
    std::optional<explore::vol::BlockLevels> blocks;
    std::map<double, std::shared_ptr<const explore::vol::BasinBlocks>> basins;     // per bound (null: none)
};

struct Shells3D {                                // the shells of an ask
    std::string of, key;
    std::optional<explore::contours::ShellPlan> plan;
    std::shared_ptr<const explore::vol::BasinBlocks> basin;            // null: all over the volume
    std::optional<double> edge;
};

// The worker that finds a close-up's shells: one ask at a time, the newest next
struct ShellWork3D {
    std::thread thread;
    std::atomic<bool> stop{false};
    ShellCache kept;                             // (the thread's own while it runs)
    std::optional<ShellAsk> newest;              // until it is answered
    bool waiting = false;                        // ... and not begun
    uint64_t serial = 0;
    ~ShellWork3D() {
        stop = true;
        if (thread.joinable()) thread.join();
    }
};

}  // namespace lamina::app
