# Quijote boxes

[Quijote](https://quijote-simulations.readthedocs.io) (Villaescusa-Navarro et al. 2020) is a library of dark matter
simulations of 1000 Mpc/h (1.49 Gpc) boxes: 15000 with the same cosmology and different initial conditions, and
thousands more with other parameters, neutrinos, dark energy, modified gravity or primordial non-Gaussianity. A box is
larger than TNG-Cluster's parent box (1 Gpc) at a much lower resolution: 512^3 particles of about 1e12 Msun, 2.9 Mpc
apart. They start on a regular grid, so PS-DTFE runs on them with its Delaunay cells and with its curved ones.
`./lamina quijote` sets a downloaded box up as a simulation like the TNG ones; the app does the same with
*Quijote Box…* in its Simulations menu.

## Get a box

The data are on Globus only. Once per computer: make a free Globus account (a Google, ORCID or university sign-in will
do), install [Globus Connect Personal](https://www.globus.org/globus-connect-personal), and tick an external disk under
its Preferences, Access. Then

```bash
./lamina quijote --get fiducial/0
```

says which folders of box 0 of the set `fiducial` to transfer (its z = 0 snapshot by default), about how large they
are, the link that opens them in Globus' web app, the folder they belong in
(`$LAMINA_DATA_ROOT/Quijote/download/fiducial/0`) and the same as commands for Globus' own command-line program.
`--snapshots 2,4` asks for others: 000 to 004 are z = 3, 2, 1, 0.5 and 0. `--list` has the sets with their cosmologies.

| | Download | Set up |
| --- | --- | --- |
| a snapshot of 512^3 particles | about 1.5 GB (an estimate; compressed) | 4.3 GB |
| the initial positions | nothing (or `--with-ics`, up to 3.8 GB) | 2.7 GB, once per box |

The first 8000 boxes of `fiducial` are certain to be on the collection the link opens; Quijote's pages disagree on
whether the other 7000 are there or in San Diego.

## Set it up

```bash
./lamina quijote $LAMINA_DATA_ROOT/Quijote/download/fiducial/0
```

writes `$LAMINA_DATA_ROOT/Quijote/Quijote-fiducial-0/` with `snapdir_099/combined_099.hdf5`, `combined_ics.hdf5` and
`quijote.json`. A folder above several boxes sets all of them up. The snapshots get the numbers of TNG's at the same
redshifts, which Lamina's defaults, figures and labels go by: 025, 033, 050, 067 and 099 for z = 3, 2, 1, 0.5 and 0
(`--keep-numbers` keeps Quijote's own). Files that are there already are compared with the download and left alone; one
that was made from something else stops the command (`--force` writes them again). `--delete-source` removes the
downloaded files once theirs are written and checked.

- **Formats.** Both of Quijote's are read: HDF5, compressed with Blosc (this needs a build with c-blosc,
  [building.md](building.md)), and Gadget's binary format. A neutrino run's neutrinos are left out (and go with the
  download under `--delete-source`).
- **Checks.** Every file of a snapshot has to be there and whole, every particle ID there once, every position inside
  the box, every velocity a number. A download that was cut off is refused with the file's name.
- **Initial positions.** Quijote's boxes start on a regular grid and number their particles along it, so a particle's
  place on the grid follows from its ID, and the initial conditions need not be downloaded. The command finds the order
  of the IDs from the snapshot itself and stops when none fits. With the `ICs` folder there, `combined_ics.hdf5` holds
  the positions at z = 127 instead (`--lattice-ics` takes the grid all the same), once their IDs are seen to number the
  particles as the snapshots' do.
- **Cosmology.** Omega_m and h come from the files, the baryon density, spectral index and sigma_8 for the theory
  curves from the set, or from the box's own `Cosmo_params.dat` in the hypercubes (put it in the box's folder), or from
  `--omega-b`, `--n-s` and `--sigma8`, which also hold for the snapshots of the box that are set up later.

## Run on it

From here a box is a simulation like any other: the app lists it, and

```bash
scripts/run_ps_dtfe.sh -s Quijote-fiducial-0 -g 512 99
./lamina voids $LAMINA_DATA_ROOT/Quijote/Quijote-fiducial-0/snapdir_099/ps_output --smooth-mpc 6
```

makes its density, velocity and stream count and the void catalogue. A box has fewer particles than TNG300-3-Dark, so a
computer that runs that one runs these. Smooth over 6 Mpc (two particle spacings) or more: below that the voids are
noise. The 1024^3 boxes (`fiducial_HR`, `latin_hypercube_HR`) are too large for 64 GB of memory: their particles alone
take some 50 GB in PS-DTFE, before the tessellation.

For [curved cells](tng.md#a-lattice-twin-for-curved-cells) give PS-DTFE the snapshot, `--ps-elements quadratic
--ps-lattice-ids` and the `--ps-lattice-tiles` the set-up printed.

PS-DTFE and DTFE also read Quijote's files as they were downloaded:

```bash
./PS-DTFE download/fiducial/0/snapdir_004/snap_004.%i.hdf5 out --periodic --mpc-unit 1000 --grid 512 \
    --ps-lagrangian-input download/fiducial/0/ICs/ics.%i.hdf5 --exact --field density_a velocity_a
```
