// What of a file is in memory now, and how fast the disk it is on reads: learnt by the whole-file reads, kept between
// sessions.
#pragma once
#include <cstdint>
#include <string>

namespace lamina::explore {

// the disk this file is on read under 1.5 GB/s in its last measured whole-file read (LAMINA_SLOW_DISK=1/0: always/never)
bool slow_disk(const std::string& path);

// ---- for the parts that read grids
namespace grids {

// the share of [off, off + len) of a mapping in memory now (the file cache's), -1 when unknown; of a large stretch 256
// pieces of 64 pages spread evenly over it stand for all (asking after the million pages of a 1024^3 grid takes longer
// than gathering a z-plane from them)
double resident_share(const char* base, int64_t off, int64_t len);
double resident_part(const char* base, int64_t off, int64_t len);       // ... asked of every page of it
// how many reads side by side pay on the disk of an open file (0: not known yet)
int known_readers(int fd);
void note_readers(int fd, int k);
// how fast a whole-file read went there (bytes/s)
void note_rate(int fd, double bps);
// (0: not measured yet. The window's thread asks at every map: the file is opened only for a disk not asked about before)
double disk_rate_of(const std::string& path);

}  // namespace grids

}  // namespace lamina::explore
