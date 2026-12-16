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

inline constexpr const char* kWebCmap = "web classes";
inline constexpr double kWebRange[2] = {-0.5, 3.5};
const std::vector<std::string>& cmap_names();         // Explore's colour maps, menu order
const std::array<uint8_t, 768>& lut(const std::string& cmap);   // 256 RGB entries (a grey ramp for an unknown name)

// log10 of the positive values; the others (zero, negative) at the smallest positive one's level ('floor', as
// grids.py drew them: the bottom of the scale) or NaN (no value on a log scale)
std::vector<double> scaled(std::vector<double> values, bool log, bool floor = true);
std::pair<double, double> range_of(const std::vector<double>& scaled_values, double clip_lo, double clip_hi,
                                   bool symmetric);
// The colour range from percentiles. 'nodata': a log map's cells <= 0 have no value (left out of the percentiles,
// drawn grey); without it they count at the smallest positive value's level (grids.py's rule)
std::pair<double, double> value_range(const std::vector<double>& values, bool log = false, double clip_lo = 1.0,
                                      double clip_hi = 99.0, bool symmetric = false, bool nodata = true);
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
