// What lamina twin's two solvers (twin_pm.cc, treepm_run.cc) write alike: the header of their snapshots, and a restart file in
// the place of the one before it.
#pragma once

#include <filesystem>
#include <functional>
#include <string>

#include <hdf5.h>

#include "../base/expansion.h"

namespace lamina {

// The Header of a snapshot at the scale factor 'a': the initial conditions' ('ics': theirs) with its time and the run's universe
// ('ol' the dark energy's, whatever its equation of state: 0 for none, and no curvature for it; 'sigma8' 0: not written)
void write_twin_header(hid_t header, hid_t ics, double a, double om, double ol, const DarkEnergy& de, double sigma8, bool double_coords);

// everything of an open file handed to the system, or an error: closing it hides a full disk while its groups are open
void on_disk(hid_t file, const std::filesystem::path& name);
// the file's data on the disk before it takes the place of an older one (a power cut must leave one whole file)
void sync_file(const std::filesystem::path& file);

// Has 'write' fill a restart file of 'bytes' beside the old one, and puts it in its place. Without room for two the old one
// goes first when the run stops here (nothing else would be left of the steps since it); on the way it stays, and there is
// none of this time: an error, as a full disk is. 'neither': what the run does when no file is left ("starts again ...")
void replace_restart_file(const std::filesystem::path& file, double bytes, bool stop, const std::string& neither,
                          const std::function<void(hid_t)>& write);

}  // namespace lamina
