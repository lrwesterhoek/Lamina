// Contour lines of an Explore map without Qt (tests/reference/gui/contours.py's 2D part, reviewed): the levels a map's colour
// scale gives (round steps, the density's ladder around its mean, the stream count's even counts, the level slider's
// factor), the colour each line is drawn in, and the lines traced at the screen's resolution (see trace below) where
// contours.py traced a copy block-averaged to 256 a side, split saddles by the centre mean and drew loose pieces.
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace lamina::explore::contours {

constexpr int kLevels = 20, kOther = 12, kMaxStreamLines = 12;
constexpr double kVoidShare = 0.75, kFinest = 0.4, kAlpha = 0.7, kLineWidthPt = 0.6, kLight = 0.5;
constexpr int kDetail = 0, kDetailMin = -36, kDetailMax = 36;

using Rgba = std::array<double, 4>;

std::string why_not(const std::string& field, const std::string& cmap = "", bool compare = false);
double nice_step(double raw);
double factor(int detail, const std::string& field = "", bool compare = false);
int from_stop(double stop, const std::string& field = "density");

struct LevelPlan {
    std::vector<double> levels;                 // the colour bar's units (log10 on a log map)
    std::optional<double> mean;                 // the density's mean level
    double below = 0, above = 0, step = 0, factor = 1;
};
LevelPlan level_plan(const std::string& field, double lo, double hi, bool log = false, bool compare = false,
                     int detail = kDetail);
std::vector<Rgba> colours(const std::vector<double>& levels, double lo, double hi, const std::string& cmap,
                          double alpha = kAlpha);
std::vector<std::array<double, 3>> solid_colours(const std::vector<double>& levels, double lo, double hi,
                                                 const std::string& cmap, double alpha = kAlpha);

// ---- the 3D volume's contour shells (contours.py shell_plan, reviewed: Luuk's choices 49-51). A shell is a surface of
// one of the map's levels (volume3d's Surface, drawn where a ray crosses it), on the side of the field where its voids
// lie: the density's minima (levels below the mean, below the shown range where the volume is clear) and, choice 51,
// the velocity divergence's and the potential's maxima (levels above 0 / in the top tail). The whole cube: levels
// enclosing at most kShellEnclosed of its cells and past its kShellLowPct-th percentile from that end; a close-up:
// levels past the void's own extreme near its centre (the 'edge'). At most kShells, every k-th level of the rule
// (the smallest k that keeps so few), the outermost first.
constexpr int kShells = 4;
constexpr double kShellEnclosed = 0.25, kShellLowPct = 0.5;
constexpr double kShellAlphaNear = 0.25, kShellAlphaDeep = 0.5;   // opacity of one crossing: outermost .. innermost
constexpr std::array<int, 3> kShellNear{205, 225, 255}, kShellDeep{60, 140, 255};
// "below" (minima), "above" (maxima) or "" (no shells for this field); scalar_dataset: the run's scalar ('Potential')
std::string shell_side(const std::string& field, const std::string& scalar_dataset = "");
struct ShellPlan {
    std::vector<double> levels;                 // the bar's units (log10 on a log map), outermost first
    std::vector<double> values;                 // the field's own
    std::vector<std::array<uint8_t, 3>> colours;
    std::vector<double> alpha;                  // opacity of one crossing
    std::string field, side;
    bool log = false;
    double spacing = 0;
};
// levels / counts: the volume's 256 levels (level 0: no value) and how many cells hold each; lo: the transfer
// function's low end (a density's shells stay below it); edge: a close-up's extreme near the void's centre; outer: a
// close-up's limit (only levels strictly between edge and outer: the shells that close around its void)
std::optional<ShellPlan> shell_plan(const std::string& field, const std::string& side, const std::vector<double>& levels,
                                    const std::vector<int64_t>& counts, double lo, bool log = false,
                                    const std::string& cmap = "", std::optional<double> edge = std::nullopt,
                                    int detail = kDetail, std::optional<double> outer = std::nullopt);
std::string describe_shells(const ShellPlan* shells);   // the 3D colour bar's tooltip
inline constexpr const char* kNoShells =
    "No contour shells in the volume for this field: they are drawn for the density (around its voids' minima), the "
    "velocity divergence and the potential (around their maxima); the planes show any field's lines";

// The lines themselves: traced on the visible window of the plane, block-averaged only as far as the screen needs
// (a block per 'target' pixels; zoomed in, every cell), saddles split by the asymptotic decider (the bilinear
// surface's saddle value), the pieces joined into whole lines (closed where they close), a periodic plane traced
// across its edge, optionally smoothed (Chaikin), with value labels on the longest lines and the reference line
// (the density's mean, or 0 on a diverging map) drawn thicker, the levels below it dashed.
using Point = std::array<double, 2>;          // (i, j): plane coordinates, cell centres at whole numbers
struct Polyline {
    std::vector<Point> pts;
    bool closed = false;
};
struct Window {
    int64_t r0 = 0, r1 = -1, c0 = 0, c1 = -1;   // rows [r0, r1), columns [c0, c1); -1: to the end
};
struct TraceOptions {
    Window window;
    int64_t target = 1024;                    // the window's larger side on screen, in pixels
    bool periodic = false;                    // the plane spans a periodic box: trace across its edges
    bool diverging = false;                   // a signed map: the 0 line is the reference
    int smooth = 0;                           // Chaikin passes
    bool labels = true;
    double min_px = 0;                        // thin crowded levels below this screen spacing (0: keep all; thin())
    int64_t max_side = 0;                     // > 0: traced on at most this many blocks a side (a quick first look)
    const std::atomic<bool>* cancel = nullptr;    // raised: stop early (the lines then incomplete: thrown away)
};
struct Traced {
    std::vector<std::vector<Polyline>> lines;  // per level
    int64_t factor = 1;                        // cells per block traced
};
struct Style {
    double width;                              // points
    bool dashed;
};
struct Label {
    double i, j, angle;                        // the place (plane coordinates) and the text's angle in the image (deg)
    std::string text;
    size_t level;
};
std::vector<Polyline> trace_level(const std::vector<double>& values, int64_t rows, int64_t cols, double level);
Traced trace(const std::vector<double>& plane, int64_t rows, int64_t cols, const std::vector<double>& levels,
             const TraceOptions& o);
std::vector<Style> styles(const LevelPlan& plan, const std::vector<double>& levels, bool diverging, bool log);
// Crowded levels thinned out (Luuk's choice 25): the plane in squares of 'block' cells; where a square holds n levels'
// lines, n / s of them stay, s the least power of 2 with block * px_per_cell * s / n >= min_px, namely the levels
// whose index differs from the reference line's ('ref') by a multiple of s, as a map keeps its index contours there.
// A line breaks where its level is dropped; the reference line and uncrowded squares keep every line.
void thin(std::vector<std::vector<Polyline>>& lines, size_t ref, int64_t rows, int64_t cols, int64_t block,
          double px_per_cell, double min_px);
std::vector<Label> labels(const std::vector<std::vector<Polyline>>& lines, const std::vector<double>& values,
                          double min_length, int per_level);

struct MapLines {
    std::vector<double> levels, values;         // values: 10^level on a log map
    std::vector<Rgba> colours;
    std::vector<Style> styles;
    std::vector<std::vector<Polyline>> lines;   // per level, plane coordinates
    std::vector<Label> labels;
    int64_t rows = 0, cols = 0, factor = 1;
    LevelPlan plan;
    bool log = false, compare = false;
    std::string field;
    int detail = kDetail;
};
// the lines of one map (nullopt: none for this field / colour map, or no level in the range)
std::optional<MapLines> map_lines(const std::vector<double>& plane, int64_t rows, int64_t cols, const std::string& field,
                                  double lo, double hi, bool log = false, const std::string& cmap = "viridis",
                                  bool compare = false, int detail = kDetail, const TraceOptions& o = {});
// the lines in the map's IMAGE pixels (x along the plane's rows, y down), scaled for a resampled picture
std::vector<std::vector<Polyline>> image_lines(const MapLines& lines, double scale0 = 1.0, double scale1 = 1.0);
std::string describe(const MapLines* lines);    // the colour bar's tooltip

}  // namespace lamina::explore::contours
