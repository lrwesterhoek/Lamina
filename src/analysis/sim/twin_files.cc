// See twin_files.h.
#include "twin_files.h"

#include <algorithm>
#include <stdexcept>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "../base/h5util.h"
#include "../base/util.h"
#include "../../gb_units.h"

namespace fs = std::filesystem;

namespace lamina {

void write_twin_header(hid_t header, hid_t ics, double a, double om, double ol, const DarkEnergy& de, double sigma8, bool double_coords) {
    h5::copy_attrs(ics, header);
    h5::set_attr_f64(header, "Time", a);
    h5::set_attr_f64(header, "Redshift", 1. / a - 1.);
    h5::set_attr_f64(header, "Omega0", om);
    h5::set_attr_f64(header, "OmegaLambda", ol);
    if (!de.lambda()) {
        h5::set_attr_f64(header, "DarkEnergyW0", de.w0);
        h5::set_attr_f64(header, "DarkEnergyWa", de.wa);
    }
    if (sigma8 > 0.) h5::set_attr_f64(header, "Sigma8", sigma8);
    if (ol == 0.) h5::set_attr_f64(header, "OmegaCurvature", 0.);   // E^2 = Omega0 / a^3 alone
    if (h5::has_attr(header, "Flag_DoublePrecision")) h5::set_attr_i64(header, "Flag_DoublePrecision", double_coords ? 1 : 0);
}

void on_disk(hid_t file, const fs::path& name) {
    if (H5Fflush(file, H5F_SCOPE_GLOBAL) < 0) throw h5::Error("cannot write " + name.string() + " (disk full?)");
}

void sync_file(const fs::path& file) {
#if !defined(_WIN32)
    const int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::fsync(fd);
    ::close(fd);
#else
    (void)file;
#endif
}

void replace_restart_file(const fs::path& file, double bytes, bool stop, const std::string& neither, const std::function<void(hid_t)>& write) {
    fs::create_directories(file.parent_path());
    const fs::path tmp = file.string() + ".part";
    const double need = 1.01 * bytes + 1e6;
    std::error_code ec;
    fs::remove(tmp, ec);
    auto room = fs::space(file.parent_path(), ec);
    bool gone = false;
    if (stop && !ec && double(room.available) < need) {
        std::error_code e2;
        const auto old = fs::file_size(file, e2);
        if (!e2 && double(room.available) + double(old) >= need) {
            gone = fs::remove(file, e2);
            room = fs::space(file.parent_path(), ec);
        }
    }
    try {
        if (!ec && double(room.available) < need)
            throw std::runtime_error("no room for the restart file (" + gb::disk(need) + ", " + gb::disk(double(room.available)) + " free)");
        const h5::Id f = h5::create_file(tmp.string());
        write(f);
        on_disk(f, tmp);
    } catch (const std::exception& e) {
        fs::remove(tmp, ec);
        if (gone) throw std::runtime_error(std::string(e.what()) + "; the restart file before it had to make room and is gone, so the run " + neither);
        throw;
    }
    sync_file(tmp);
    put_in_place(tmp.string(), file.string());
}

}  // namespace lamina
