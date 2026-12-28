// The lamina subcommands besides 'voids' (lamina_main.cc dispatches to them). Each takes the arguments after its name
// (argv[0] is the subcommand) and returns the program's exit status.
#pragma once

namespace lamina {

int run_coarse(int argc, char** argv);      // coarse copies of a 3D output's grids
int run_bricks(int argc, char** argv);      // fast-read (32^3 brick) copies of a 3D output's grids (bricks.cc)
int run_meanfield(int argc, char** argv);   // mean-field divergence and shear grids
int run_diskplan(int argc, char** argv);    // the files a pipeline step writes, before it runs (disk_plan.h)
int run_field_table(int argc, char** argv); // the field table (src/field_table.h), as text or JSON
int run_manifest(int argc, char** argv);    // an output's manifest; record or check a run (manifest.h)
int run_plane(int argc, char** argv);       // an image plane's sample points
int run_compare(int argc, char** argv);     // A/B two grid sets of one snapshot
int run_ics(int argc, char** argv);         // h-free initial conditions
int run_demo_snapshot(int argc, char** argv); // the Custom job's demo snapshot (tool_demo.cc)
int run_merge(int argc, char** argv);       // TNG chunks -> combined files
int run_columns(int argc, char** argv);     // a stack's column copies
int run_stack(int argc, char** argv);       // slice stacks, point or exact
int run_profiles(int argc, char** argv);    // void-centred stacked profiles
int run_environment(int argc, char** argv); // void-in-void / void-in-cloud
int run_population(int argc, char** argv);
int run_shapes(int argc, char** argv);      // the void shapes' statistics, KDEs and BBKS's theory (shape figures)  // void counts, shapes, abundance and the size function
int run_convergence(int argc, char** argv); // the voids against block-averaged grids / another estimator
int run_fate(int argc, char** argv);        // void fates between snapshots by member particles
int run_basins(int argc, char** argv);      // the voids of one snapshot followed by their cores into watershed basins
int run_void_tree(int argc, char** argv);   // which void lies inside which, the walls between them, which stand out
int run_fields(int argc, char** argv);
int run_fieldstats(int argc, char** argv);
int run_pointmaps(int argc, char** argv);
int run_redshifts(int argc, char** argv);
int run_skeleton(int argc, char** argv);
int run_skeleton_mesh(int argc, char** argv);   // the caustic skeleton as surfaces and lines (caustic_skeleton.h)
int run_critical(int argc, char** argv);    // one field's minima, saddles and maxima (critical.h)
int run_correlation(int argc, char** argv); // the voids' marked shape and orientation correlations with separation
int run_phi_voids(int argc, char** argv);   // the potential's maxima among the voids (match, separations, profile)
int run_veldiv(int argc, char** argv);      // the velocity divergence against the density contrast
int run_spectrum(int argc, char** argv);    // the density power spectrum against linear theory
int run_shear(int argc, char** argv);       // the shear's magnitude and triaxiality on the middle slices
int run_track(int argc, char** argv);       // voids followed back in time (merger-tree tracers or member particles)
int run_halos(int argc, char** argv);       // subhalos followed back along their merger-tree branch
int run_void_halos(int argc, char** argv);  // halos in and around the voids: profiles, bias, census, mass function
int run_halo_assembly(int argc, char** argv);   // halo formation, accretion, mergers against r / R_v and web class
int run_phase_halos(int argc, char** argv);     // halos in the phase-space fields (stream count, caustic class, FoF)
int run_tidal_torque(int argc, char** argv);    // tidal-torque theory per halo: spin predicted from the ICs vs final
int run_satellites(int argc, char** argv);       // satellite orbits: infall, pericentres, backsplash, merging times
int run_slices(int argc, char** argv);      // the density, velocity, divergence and shear maps of the middle slices
int run_export(int argc, char** argv);      // the void catalogue as CSV + HDF5 with units and settings
int run_run(int argc, char** argv);         // the batch drivers (run_ps_dtfe.sh, run_dtfe.sh): their dry run
int run_split_log(int argc, char** argv);   // a program's two logs, for the pipes that lamina and the app write
void supersede_earlier_run(const std::string& root);     // after a run of the program: an earlier run's other files at 'root' set aside
int run_runs(int argc, char** argv);        // earlier runs read back from their run logs (the Runs browser)
int run_runs_list(int argc, char** argv);   // ... every set of grids on disk, as Explore lists them
int run_runs_grids(int argc, char** argv);  // ... the grids of a twin's, zoom's or box's snapshots, in their place
int run_runs_place(int argc, char** argv);  // ... that place, for one snapshot
int run_job(int argc, char** argv);
int run_streams(int argc, char** argv);     // the per-stream maps of a --ps-cell-streams output (src/cell_stream_maps.h)
int run_stream_velocities(int argc, char** argv);   // every stream at chosen points: density, velocity, start
int explore_tables_tool(int argc, char** argv);  // 'explore tables': what Explore's presets read, made ahead (tool_tables.cc)
int run_fold_class(int argc, char** argv);     // void, wall, filament or halo from the axes along which matter has crossed
int run_multistream(int argc, char** argv);    // the share of the volume with three streams or more, counted at points (sheet_count.h)
int run_nexus(int argc, char** argv);       // node, filament, wall or void: the NEXUS+ map over several scales (nexus.h)
int run_tng_fields(int argc, char** argv);  // TNG's own potential, dispersion and gas as grids (tng_columns.h)
int run_anti_halos(int argc, char** argv);  // a twin against its mirror universe (lamina twin --invert): halos and their voids
int run_quijote(int argc, char** argv);     // downloaded Quijote boxes into Lamina's layout (quijote.h)
int run_twin(int argc, char** argv);        // a lattice-start twin of a TNG box (monofonIC + Gadget-4 settings, runs, seed check)
int run_box_set(int argc, char** argv);     // many boxes with different seeds, their voids combined (lamina twin + PS-DTFE + voids)
int run_zoom(int argc, char** argv);        // a cluster of a twin simulated again at 2, 4 or 8 times its resolution
int run_explore(int argc, char** argv);     // the Explore tab's data side: runs with grids, what their grids are         // the launcher's run jobs worked out (settings, checks, commands, steps)

}  // namespace lamina
