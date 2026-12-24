/* GB as the computer counts them, for every size that is shown or typed: memory in 2^30 bytes (a computer with 64 GB of
   memory has 64 of them), disks and files in 10^9 bytes, as the Finder shows them. Plain C++17, no project headers. */
#ifndef LAMINA_GB_UNITS_H
#define LAMINA_GB_UNITS_H

#include <cstdio>
#include <string>

namespace gb {

constexpr double kMemory = 1073741824.;
constexpr double kDisk = 1.e9;

// '1,234 GB', '12.3 GB', '< 0.1 GB', '0 GB'
inline std::string text(double bytes, double unit) {
    const double v = bytes / unit;
    if (v < 0.05) return v > 0. ? "< 0.1 GB" : "0 GB";
    char b[64];
    std::snprintf(b, sizeof b, v < 99.95 ? "%.1f" : "%.0f", v);
    std::string s = b;
    if (v >= 99.95)
        for (size_t k = s.size(); k > 3; k -= 3) s.insert(k - 3, ",");
    return s + " GB";
}
inline std::string memory(double bytes) { return text(bytes, kMemory); }
inline std::string disk(double bytes) { return text(bytes, kDisk); }

}  // namespace gb

#endif
