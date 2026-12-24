/* The computer's memory now, one answer for PS-DTFE, DTFE, lamina and the app: what is installed (or the smaller memory a
   batch job or container allows, machine_limits.h), what is free for new allocations, and how short of memory the system
   says it is. Free is what Activity Monitor leaves beside its "Memory Used": the file cache counts as free (it is
   dropped), compressed memory does not. LAMINA_RAM_GB and LAMINA_FREE_GB stand in for the two (tests, unusual machines).
   Plain C++17, header only. */
#ifndef LAMINA_FREE_MEMORY_H
#define LAMINA_FREE_MEMORY_H

#include <cstdio>
#include <string>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#else
#include <unistd.h>
#endif
#ifdef _WIN32
#include "posix_compat.h"   // (sysconf and the available memory, from src/win_compat.cc)
#endif

#include "env_knobs.h"
#include "gb_units.h"
#include "machine_limits.h"

namespace memory_now {

// the installed memory in bytes; 0 when the system cannot tell
inline double installed() {
    if (const double v = Env::real("LAMINA_RAM_GB", 0.); v > 0.) return v * gb::kMemory;
#ifdef __APPLE__
    int64_t mem = 0;
    size_t len = sizeof mem;
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) return machine_limits::memory_limit_bytes(double(mem));
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page > 0) return machine_limits::memory_limit_bytes(double(pages) * double(page));
#endif
    return 0.;
}

// the bytes free for new allocations; < 0 when the system cannot tell. macOS: the memory less the app memory (anonymous
// less purgeable), the wired and the compressed; Linux: MemAvailable; Windows: the available physical memory. Inside a
// cgroup's limit at most what the limit leaves.
inline double available() {
    if (const double v = Env::real("LAMINA_FREE_GB", 0.); v > 0.) return v * gb::kMemory;
    double free = -1.;
#ifdef __APPLE__
    int64_t mem = 0;
    size_t len = sizeof mem;
    vm_size_t page = 0;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0 && host_page_size(mach_host_self(), &page) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
        const double used = (double(vm.internal_page_count) - double(vm.purgeable_count) + double(vm.wire_count) +
                             double(vm.compressor_page_count)) * double(page);
        free = double(mem) > used ? double(mem) - used : 0.;
    }
#elif defined(_WIN32)
    free = available_physical_bytes();
#else
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char key[64];
        double value;
        while (std::fscanf(f, "%63s %lf kB\n", key, &value) == 2)
            if (std::string(key) == "MemAvailable:") {
                free = value * 1024.;
                break;
            }
        std::fclose(f);
    }
#endif
    return machine_limits::limited_available_bytes(free);
}

// how short of memory the computer is: the macOS kernel's own level; elsewhere from the share that is free (under 10%
// high, under 4% critical)
enum class Pressure { unknown, normal, high, critical };
inline Pressure pressure() {
#ifdef __APPLE__
    int level = 0;
    size_t len = sizeof level;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, nullptr, 0) != 0) return Pressure::unknown;
    return level >= 4 ? Pressure::critical : level >= 2 ? Pressure::high : level == 1 ? Pressure::normal : Pressure::unknown;
#else
    const double all = installed(), free = available();
    if (!(all > 0.) || free < 0.) return Pressure::unknown;
    return free < 0.04 * all ? Pressure::critical : free < 0.10 * all ? Pressure::high : Pressure::normal;
#endif
}

}  // namespace memory_now

#endif
