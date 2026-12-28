// How the Explore tab draws a plane (tests/reference/gui/grids.py's colour and ticks, no Qt): the log scale, the colour
// range from percentiles, the colour tables, the 2D smoothing, round ticks for the axes and the colour bar.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "grid.h"

namespace lamina::explore {

using Plane = Grid<double>;          // one plane: dim 2, n0 rows, n1 columns (n2 = 1)
Plane make_plane(int64_t rows, int64_t cols);

const std::vector<std::string>& cmap_names();         // Explore's colour maps, menu order
const std::array<uint8_t, 768>& lut(const std::string& cmap);   // 256 RGB entries (a grey ramp for an unknown name)

// The colours of a map whose values are 0, 1, 2, …, each with a name (none for the colour map of a quantity)
struct NamedColours {
    std::vector<std::string> names;
    std::vector<std::array<uint8_t, 3>> rgb;
    std::pair<double, double> range() const { return {-0.5, double(names.size()) - 0.5}; }
};
// "classes", "classes2d", "flag"; the grids of classes: "fold_class", "nexus_class"; "web", "web_halos" (these beside each
// other and the density: one palette); folded_cmap's
const NamedColours* named_colours(const std::string& cmap);
std::string folded_cmap(const std::string& a, const std::string& b);      // folded in neither of two runs (0), in both, in 'a' only, in 'b' only
std::array<uint8_t, 768> lut_over(const std::string& cmap, double lo, double hi);   // lut, a named value's colour its own

// 'streams' over the count of streams: this range and no other, and the ticks of its colours, 1, 3, 5, 7, 9 and 11 or
// more (none for another colour map, range or scale)
inline constexpr std::pair<double, double> kStreamRange{0.0, 12.0};
bool stream_bands(const std::string& field, const std::string& cmap, bool log);
std::vector<std::pair<double, std::string>> band_ticks(const std::string& cmap, double lo, double hi, bool log);

// ---- two fields in one map: the colours of one, each as bright as it can be, times a brightness 0 .. 1 that the
// density of the same cells gives: its log10 from kLightClip % of the cube's cells to all but kLightClip %, from
// kLightFloor (the hue still to be seen) to 1. Of a signed field from kLightFloorSigned: the colours beside its white are
// pale, and as dark as kLightFloor a pale red is a brown and a void's black
inline constexpr double kLightClip = 1.0, kLightFloor = 0.12, kLightFloorSigned = 0.3, kLightPower = 0.8;
double lightness(double density, double lo, double hi, double floor = kLightFloor);       // lo, hi: log10; no density: the floor
void full_bright(uint8_t* rgb);                               // the colour with its hue and saturation, at full brightness
std::array<uint8_t, 768> full_bright(std::array<uint8_t, 768> lut);
std::vector<std::pair<double, std::string>> light_ticks(double lo, double hi);     // a few densities on its log10 scale

// log10 of the positive values; the others (zero, negative) at the smallest positive one's level ('floor', as
// grids.py drew them: the bottom of the scale) or NaN (no value on a log scale)
std::vector<double> scaled(std::vector<double> values, bool log, bool floor = true);
std::pair<double, double> range_of(const std::vector<double>& scaled_values, double clip_lo, double clip_hi,
                                   bool symmetric);
// The colour range from percentiles. 'nodata': a log map's cells <= 0 have no value (left out of the percentiles,
// drawn grey); without it they count at the smallest positive value's level (grids.py's rule)
std::pair<double, double> value_range(const std::vector<double>& values, bool log = false, double clip_lo = 1.0,
                                      double clip_hi = 99.0, bool symmetric = false, bool nodata = true);
// ... of the n values at 'v' (the same numbers; no copy of them unless a log scale counts the cells <= 0)
std::pair<double, double> range_of(const double* scaled_values, int64_t n, double clip_lo, double clip_hi,
                                   bool symmetric);
std::pair<double, double> value_range(const double* values, int64_t n, bool log, double clip_lo, double clip_hi,
                                      bool symmetric, bool nodata);
inline constexpr std::array<uint8_t, 3> kNoDataRgb{128, 128, 128};    // the "no value" grey (NaN, <= 0 on a log map)
struct Colored {
    std::vector<uint8_t> rgb;        // rows x cols x 3
    double vmin = 0, vmax = 1;
    int64_t nodata = 0;              // cells drawn grey: NaN, or <= 0 on a log map (with 'nodata')
};
Colored colorize(std::vector<double> values, const std::string& cmap = "viridis", bool log = false,
                 double clip_lo = 1.0, double clip_hi = 99.0, bool symmetric = false,
                 std::optional<std::pair<double, double>> vrange = std::nullopt, bool nodata = true);

// Gaussian in cells, in place: wrapped at the edges of a whole periodic plane (scipy's 'wrap'), else mirrored
// ('reflect'), so a window or an open box takes nothing from its far side
void smooth(Plane& p, double sigma, bool wrap = true);
// ... with its own sigma (cells) along the rows and the columns (a hi-res cut's rectangular cells: one length in Mpc)
void smooth2(Plane& p, double sigma_rows, double sigma_cols, bool wrap = false);
// ... the same Gaussian (scipy's weights, truncated at 4 sigma, over the same edge extension) as a convolution by FFT
// along an axis whose sigma is more than 'fft_above' cells: the cost no longer grows with the width, the values differ
// from the direct sums at rounding level; a line holding a NaN or an infinity is summed directly (as scipy, it stays
// local). fft_above <= 0: smooth2.
void smooth2_fft(Plane& p, double sigma_rows, double sigma_cols, bool wrap, double fft_above);
// the hi-res planes' smoothing goes by FFT along an axis of more than this many cells (Luuk's choice, 16 Dec)
inline constexpr double kSmoothFftAbove = 8.0;
// smooth(p, sigma, true) of a whole periodic plane by one 2D FFT round trip (scipy's weights, truncated at 4 sigma,
// wrapped on the plane's circles; the cost does not grow with the width, the values differ from the direct sums at
// rounding level), 'in' (n0 x n1) into 'out' (in place allowed); false, 'out' untouched, when 'in' holds a value
// that is not finite (smooth keeps such a value local). For colour ranges, not the map's own plane.
bool smooth_periodic_fft(const double* in, int64_t n0, int64_t n1, double sigma, double* out);
// a whole-cube colour range's planes smoothed by smooth_periodic_fft above this many cells (below, the direct sums
// cost less)
inline constexpr double kRangeFftAbove = 2.5;

// An RGB picture (w x h, rows of w pixels) shrunk to tw x th by averaging each target pixel's area of it (a box
// filter with fractional edges): a fine pattern becomes its mean colour instead of the moire that sampling makes
// (reviewed addition; Qt's smooth transform samples). Not for enlarging: tw <= w and th <= h.
std::vector<uint8_t> area_downscale(const std::vector<uint8_t>& rgb, int64_t w, int64_t h, int64_t tw, int64_t th);
// ... of the w x h part at (x0, y0) of a picture whose rows are 'stride' bytes apart (no copy of the part)
std::vector<uint8_t> area_downscale(const uint8_t* rgb, int64_t stride, int64_t x0, int64_t y0, int64_t w, int64_t h,
                                    int64_t tw, int64_t th);

std::vector<double> nice_ticks(double lo, double hi, int n = 5, bool integer = false);
std::string tick_text(double v, const std::vector<double>& ticks);
double nice_length(double span, double frac = 0.2);
std::string decade_text(int64_t k);
std::vector<std::pair<double, std::string>> colorbar_ticks(double lo, double hi, bool log = false, int n = 5);

}  // namespace lamina::explore
