# Credits

The code itself is Lamina's own, except for the first three [programs](#programs) and the headers named under the README's
[licence](../README.md#licence). Each line says what Lamina does and names the work it comes from, or a work that had the
idea before.

## People

- **Luuk Westerhoek**: Lamina: its own form of phase-space DTFE, the exact cell averages, the fields at chosen points,
  the dark-matter-only (DMO) runs, the analysis and the app
- **Marius Cautun**: the DTFE public software, which Lamina began from, and NEXUS+ with Rien van de Weygaert and
  Bernard Jones
- **Rien van de Weygaert**: DTFE and its use for the cosmic web, watershed voids and the caustic skeleton; discussions
  about the method and the implementation
- **Willem Schaap**: DTFE, with Rien van de Weygaert, and the picture in the README
- **Erwin Platen**: the first version of the density interpolation in the DTFE public software, and the watershed
  method for voids
- **Job Feldbrugge**: phase-space DTFE and the caustic skeleton
- **Johan Hidding and Benjamin Hertzsch**: the caustic skeleton, with Job Feldbrugge
- **Tom Abel and Devon Powell**: exact cell averages; the dark matter sheet in phase space, by Tom Abel with Oliver
  Hahn and Ralf Kaehler; the program r3d, by Devon Powell
- **Oliver Hahn**: the dark matter sheet; curved cells and density-weighted velocities, with Raul Angulo; and
  monofonIC
- **Bernard Jones and Miguel Aragón-Calvo**: the multiscale morphology filter with Rien van de Weygaert, the
  forerunner of NEXUS+
- **Johan Hidding, Miguel Aragón-Calvo, Patrick Bos, Pratyush Pranav, Monique Teillaud, Manuel Caroli, Gert Vegter and
  Bernard Jones**: suggestions, help with CGAL and encouragement for the DTFE public software
- **Dylan Nelson**: posted the random seeds of TNG's initial conditions on the TNG forum, from which Lamina rebuilds
  TNG's initial phases

## Programs

- **DTFE public software**, by Marius Cautun and Rien van de Weygaert: where Lamina began; the program `DTFE` still
  has that software's cell averages from sample points in each tetrahedron or each cell, its check that the padding
  around the box is wide enough, and its grid in spherical coordinates around an observer; the demo snapshot came with
  it ([Cautun & van de Weygaert 2011, arXiv:1105.0370][cautun2011]; [code](https://github.com/MariusCautun/DTFE))
- **r3d**, by Devon Powell, Los Alamos National Laboratory: cuts a tetrahedron at the faces of a cell and integrates
  over the piece ([Powell & Abel 2015, J. Comput. Phys. 297, 340][powell2015];
  [code](https://github.com/devonmpowell/r3d))
- **kdtree2**, by Matthew Kennel: finds a particle's neighbours for SPH in a k-d tree ([Kennel 2004,
  arXiv:physics/0408067][kennel2004]; [Bentley 1975, Commun. ACM 18, 509][bentley1975])
- **PyPSI**, by Devon Powell, Tom Abel and Goran Jelic-Cizmek: exact averages over the dark matter sheet; the
  annihilation grids and the velocities at a point follow it ([code](https://github.com/devonmpowell/PyPSI))

## Density and velocity from particles

- **DTFE**: a density at every particle from the volume of the Delaunay cells around it, linear inside each cell
  ([Schaap & van de Weygaert 2000, A&A 363, L29][schaap2000]; [Schaap 2007, PhD thesis, University of
  Groningen][schaap2007]; [van de Weygaert & Schaap 2009, Lect. Notes Phys. 665, 291][vdwschaap2009])
- **Velocity from a tessellation**: linear inside each Delaunay cell, so its gradient is constant there; averages over
  a grid cell are weighted by volume, not by mass ([Bernardeau & van de Weygaert 1996, MNRAS 279,
  693][bernardeau1996])
- **Exact cell averages**: the fields of each tetrahedron integrated exactly over its overlap with every grid cell
  ([Powell & Abel 2015, J. Comput. Phys. 297, 340][powell2015])
- **Gradients from a cell's faces**: a grid cell's mean velocity and density gradients from exact integrals over its
  faces, folds inside included ([Barth & Jespersen 1989, AIAA paper 89-0366][barth1989])
- **Voronoi densities**: each grid cell takes the density of the particle nearest to its centre: that particle's mass
  over the volume of its Voronoi cell ([Voronoi 1908, J. reine angew. Math. 134, 198][voronoi1908]; [Schaap 2007, PhD
  thesis, University of Groningen][schaap2007])
- **NGP, CIC, TSC and PCS grids**: a particle's mass shared over 1, 2, 3 or 4 cells along each axis, on two interlaced
  grids against aliasing if asked ([Hockney & Eastwood 1981, Computer Simulation Using Particles,
  McGraw-Hill][hockney1981]; [Birdsall & Fuss 1969, J. Comput. Phys. 3, 494][birdsall1969]; [Chaniotis & Poulikakos
  2004, J. Comput. Phys. 197, 253][chaniotis2004]; [Sefusatti, Crocce, Scoccimarro & Couchman 2016, MNRAS 460,
  3624][sefusatti2016])
- **SPH densities**: the cubic spline kernel over a particle's nearest neighbours, made symmetric for each pair, after
  the manual of StarCrash, a program by Joshua Faber, James Lombardi and Frederic Rasio ([Lucy 1977, AJ 82,
  1013][lucy1977]; [Gingold & Monaghan 1977, MNRAS 181, 375][gingold1977]; [Monaghan & Lattanzio 1985, A&A 149,
  135][monaghan1985]; [Hernquist & Katz 1989, ApJS 70, 419][hernquist1989])

## The dark matter sheet

- **Phase-space DTFE**: the tessellation is made of the initial positions and carried along with the particles, so
  that every stream keeps its own density and velocity ([Feldbrugge 2024, MNRAS 536, 807][feldbrugge2024])
- **The dark matter sheet**: the matter as a folded sheet of tetrahedra in phase space, and the number of streams at a
  point ([Abel, Hahn & Kaehler 2012, MNRAS 427, 61][abel2012]; [Shandarin, Habib & Heitmann 2012, Phys. Rev. D 85,
  083005][shandarin2012])
- **The sheet put exactly on a grid**: exact cell averages of the sheet's tetrahedra; the paper gives each tetrahedron
  a density that varies linearly, Lamina a constant one ([Wojtak, Powell & Abel 2016, MNRAS 458, 4431][wojtak2016])
- **Curved cells**: a tri-quadratic element through 27 particles that started on a lattice, cut into small straight
  tetrahedra ([Hahn & Angulo 2016, MNRAS 455, 1115][hahn2016])
- **Density-weighted velocity**: the mean over the streams with their densities as weights, and its divergence, shear
  and vorticity ([Hahn, Angulo & Abel 2015, MNRAS 454, 3920][hahn2015])
- **Dark matter annihilation**: the mean squared density of a cell as a sum over its streams and their pairs, as
  [PyPSI](https://github.com/devonmpowell/PyPSI) does it, with a limit on the density of a caustic ([Powell & Abel
  2015, J. Comput. Phys. 297, 340][powell2015]; [Vogelsberger, White, Mohayaee & Springel 2009, MNRAS 400,
  2174][vogelsberger2009])
- **Caustic classes**: grid cells marked where the sheet folds, by the number of axes that have collapsed there, with
  candidates for umbilics and, on request, for cusps and swallowtails ([Arnold, Shandarin & Zeldovich 1982, Geophys.
  Astrophys. Fluid Dyn. 20, 111][arnold1982]; [Hidding, Shandarin & van de Weygaert 2014, MNRAS 437,
  3442][hidding2014]; [Feldbrugge, van de Weygaert, Hidding & Feldbrugge 2018, JCAP 05, 027][feldbrugge2018])
- **Caustic skeleton**: the web's walls and filaments from the eigenvalues of the smoothed initial deformation, moved
  along with the particles and drawn in the papers' colours: walls red, filaments blue and green ([Feldbrugge, van de
  Weygaert, Hidding & Feldbrugge 2018, JCAP 05, 027][feldbrugge2018]; [Hertzsch, Feldbrugge, Rodriguez & van de
  Weygaert 2025, arXiv:2510.02419][skeleton2510]; [Hertzsch, Feldbrugge & van de Weygaert 2026,
  arXiv:2604.18209][hertzsch2026])
- **ORIGAMI**: void, wall, filament or halo by the number of axes along which a particle has crossed others ([Falck,
  Neyrinck & Szalay 2012, ApJ 754, 126][falck2012])
- **A smooth sheet by kriging**: the most probable displacement and velocity through the particles, given a power
  spectrum (Krige 1951, J. Chem. Metall. Min. Soc. S. Afr. 52, 119; [Matheron 1963, Econ. Geol. 58,
  1246][matheron1963]; [Rybicki & Press 1992, ApJ 398, 169][rybicki1992])

## Voids

- **Voids as minima of the smoothed density**: their ellipticity and prolateness from the curvature there, beside
  those of a Gaussian random field ([Bardeen, Bond, Kaiser & Szalay 1986, ApJ 304, 15][bbks1986])
- **A void's radius at shell crossing**: where the mean density inside is 0.2 of the cosmic mean; one of a void's
  radii ([Blumenthal, da Costa, Goldwirth, Lecar & Piran 1992, ApJ 388, 234][blumenthal1992]; [Sheth & van de Weygaert
  2004, MNRAS 350, 517][sheth2004]; [Colberg et al. 2005, MNRAS 360, 216][colberg2005])
- **Watershed voids**: each void is the basin of a density minimum (Beucher & Lantuéjoul 1979, Proc. Int. Workshop on
  Image Processing, Rennes; [Platen, van de Weygaert & Jones 2007, MNRAS 380, 551][platen2007])
- **Voids within voids**: joined over the lowest wall between them, as the programs ZOBOV and VIDE do ([Neyrinck 2008,
  MNRAS 386, 2101][neyrinck2008]; [Lavaux & Wandelt 2012, ApJ 754, 109][lavaux2012]; [Sutter et al. 2015, Astron.
  Comput. 9, 1][sutter2015])
- **Persistence**: how much denser than its centre a void's lowest wall is; the deeper of two voids lives on
  ([Edelsbrunner, Letscher & Zomorodian 2002, Discrete Comput. Geom. 28, 511][edelsbrunner2002]; [Sousbie 2011, MNRAS
  414, 350][sousbie2011])
- **Void-in-void and void-in-cloud**: told apart by the flow around a void or by the density within 2 or 3 of its
  radii; also called R type (rising profile) and S type (shell) ([Sheth & van de Weygaert 2004, MNRAS 350,
  517][sheth2004]; [Ceccarelli et al. 2013, MNRAS 434, 1435][ceccarelli2013])
- **Abundance of voids**: from excursion sets with two barriers, and with the volume conserved ([Sheth & van de
  Weygaert 2004, MNRAS 350, 517][sheth2004]; [Jennings, Li & Hu 2013, MNRAS 434, 2167][jennings2013])
- **Universal density profile of voids**: four parameters fitted to the stacked voids of each size ([Hamaus, Sutter &
  Wandelt 2014, Phys. Rev. Lett. 112, 251302][hamaus2014])
- **Halo bias around voids**: the haloes' contrast against the matter's, one straight line through all shells
  ([Pollina et al. 2017, MNRAS 469, 787][pollina2017])
- **Anti-haloes**: the matter that forms a halo when the signs of the initial density field are reversed fills a void
  in the original run ([Pontzen, Slosar, Roth & Peiris 2016, Phys. Rev. D 93, 103519][pontzen2016]; [Shim, Park, Kim &
  Hwang 2021, ApJ 908, 211][shim2021]; [Stopyra, Peiris & Pontzen 2021, MNRAS 500, 4173][stopyra2021])
- **Following voids through time**: by the particles they share, as in the paper, or by the motion of the subhaloes
  around them ([Sutter et al. 2014, MNRAS 445, 1235][sutter2014])
- **Voids as single-stream regions**: regions without shell crossing, their centres and radii from the largest spheres
  that fit between the multi-stream cells ([Shandarin, Habib & Heitmann 2012, Phys. Rev. D 85, 083005][shandarin2012];
  [Falck & Neyrinck 2015, MNRAS 450, 3239][falck2015])
- **Alignment with the tidal field**: of a void's axes ([Platen, van de Weygaert & Jones 2008, MNRAS 387,
  128][platen2008])

## The cosmic web

- **Multiscale morphology filter**: the forerunner of NEXUS+: nodes, filaments and walls told apart by the eigenvalues
  of the smoothed density's Hessian, with the strongest signal over several smoothing scales kept, an idea from
  medical images ([Frangi, Niessen, Vincken & Viergever 1998, Proc. MICCAI 98, 130][frangi1998]; [Aragón-Calvo, Jones,
  van de Weygaert & van der Hulst 2007, A&A 474, 315][aragon2007])
- **NEXUS+**: nodes from the smoothed density, at least as dense as a halo that has just virialised; filaments and
  walls from its smoothed logarithm; the rest voids ([Cautun, van de Weygaert & Jones 2013, MNRAS 429,
  1286][cautun2013]; [Cautun, van de Weygaert, Jones & Frenk 2014, MNRAS 441, 2923][cautun2014]; [Bryan & Norman 1998,
  ApJ 495, 80][bryan1998])
- **T-web**: a halo's place in the web by the number of the tidal field's eigenvalues above a threshold ([Hahn,
  Porciani, Carollo & Dekel 2007, MNRAS 375, 489][hahn2007]; [Forero-Romero et al. 2009, MNRAS 396, 1815][forero2009])

## Haloes and subhaloes

- **Friends of friends**: particles closer than 0.2 of the mean spacing belong to one group ([Davis, Efstathiou, Frenk
  & White 1985, ApJ 292, 371][davis1985])
- **SUBFIND and SubLink**: the subhaloes and merger trees of TNG, read from its files ([Springel, White, Tormen &
  Kauffmann 2001, MNRAS 328, 726][subfind2001]; [Rodriguez-Gomez et al. 2015, MNRAS 449, 49][rodriguez2015])
- **Halo shapes**: from the inertia tensor, iterated in the halo's own ellipsoid or a thin shell of it, with a mark
  inside the radius where two-body relaxation spoils them ([Dubinski & Carlberg 1991, ApJ 378, 496][dubinski1991];
  [Allgood et al. 2006, MNRAS 367, 1781][allgood2006]; [Zemp, Gnedin, Gnedin & Kravtsov 2011, ApJS 197, 30][zemp2011];
  [Power et al. 2003, MNRAS 338, 14][power2003])
- **Assembly bias**: formation redshift and accretion rate ranked among haloes of nearly the same mass, against the
  distance to the nearest void and the place in the cosmic web ([Sheth & Tormen 2004, MNRAS 350,
  1385][shethtormen2004]; [Gao, Springel & White 2005, MNRAS 363, L66][gao2005])
- **Splashback radius**: where a stacked density profile, or Diemer and Kravtsov's profile fitted to it, is steepest,
  beside the published relation with accretion rate ([Adhikari, Dalal & Chamberlain 2014, JCAP 11, 019][adhikari2014];
  [Diemer & Kravtsov 2014, ApJ 789, 1][diemer2014]; [More, Diemer & Kravtsov 2015, ApJ 810, 36][more2015]; [O'Neil et
  al. 2021, MNRAS 504, 4649][oneil2021])
- **Splashback from orbits**: percentiles of satellites' first apocentres; Diemer's fit for particles, with Colossus's
  coefficients ([Diemer 2017, ApJS 231, 5][diemer2017]; [Diemer, Mansfield, Kravtsov & More 2017, ApJ 843,
  140][diemer2017b]; [Diemer 2018, ApJS 239, 35][diemer2018]; [Diemer 2020, ApJ 903, 87][diemer2020])
- **Orbits of satellites**: when a satellite merges, from its mass ratio to the halo and its orbit at infall; and
  distance against radial velocity, with the median time since infall ([Boylan-Kolchin, Ma & Quataert 2008, MNRAS 383,
  93][boylan2008]; [Oman, Hudson & Behroozi 2013, MNRAS 431, 2307][oman2013])
- **Tidal torques**: how a halo gains its spin, tested halo by halo ([Peebles 1969, ApJ 155, 393][peebles1969];
  [Doroshkevich 1970, Astrofizika 6, 581][doroshkevich1970]; [White 1984, ApJ 286, 38][white1984]; [Porciani, Dekel &
  Hoffman 2002, MNRAS 332, 325][porciani2002])
- **Spin and shape against the tidal field**: the angles of a halo's spin, long and short axes with the field's three
  axes, through time ([Aragón-Calvo, van de Weygaert, Jones & van der Hulst 2007, ApJ 655, L5][aragon2007spin]; [Hahn,
  Porciani, Carollo & Dekel 2007, MNRAS 375, 489][hahn2007])

## Cosmology

- **Dark energy with w0 and wa**: w = w0 + wa (1 - a) ([Chevallier & Polarski 2001, Int. J. Mod. Phys. D 10,
  213][chevallier2001]; [Linder 2003, Phys. Rev. Lett. 90, 091301][linder2003])
- **Transfer function without wiggles**: the shape of the linear power spectrum for the theory curves and a zoom's new
  small waves ([Eisenstein & Hu 1998, ApJ 496, 605][eisenstein1998])
- **Halofit**: the nonlinear power spectrum with the coefficients of 2012, flat and open forms weighted as in CAMB
  ([Smith et al. 2003, MNRAS 341, 1311][smith2003]; [Takahashi, Sato, Nishimichi, Taruya & Oguri 2012, ApJ 761,
  152][takahashi2012]; [Lewis, Challinor & Lasenby 2000, ApJ 538, 473][lewis2000])

## Dark-matter-only runs and zooms

A DMO run follows dark matter only. Lamina's usually have the initial phases of a TNG box and start from a cubic lattice.
A zoom follows one object of such a run again, at high resolution.

- **Particle-mesh gravity**: mass to a mesh, Poisson's equation by FFT, forces back to the particles ([Hockney &
  Eastwood 1981, Computer Simulation Using Particles, McGraw-Hill][hockney1981])
- **FastPM's kick and drift factors**: keep linear growth exact at any step length ([Feng, Chu, Seljak & McDonald
  2016, MNRAS 463, 2273][feng2016])
- **TreePM**: the short-range force from a tree, where a group of particles far enough away counts as one body, and
  the long-range force from a mesh, split with erf ([Barnes & Hut 1986, Nature 324, 446][barneshut1986]; [Bagla 2002,
  J. Astrophys. Astron. 23, 185][bagla2002])
- **Gadget's choices for tree gravity**: spline softening, nodes opened by their force error, each particle's own time
  step in powers of two ([Springel, Yoshida & White 2001, New Astron. 6, 79][springel2001]; [Springel 2005, MNRAS 364,
  1105][springel2005])
- **Zoom simulations**: one object at high resolution, with particles that grow heavier away from it ([Katz & White
  1993, ApJ 412, 455][katz1993]; [Tormen, Bouchet & White 1997, MNRAS 286, 865][tormen1997])
- **Small waves for a zoom**: added to the waves of the run it comes from, out of white noise tied to each lattice
  site and level ([Bertschinger 2001, ApJS 137, 1][bertschinger2001]; [Hahn & Abel 2011, MNRAS 415,
  2101][hahnabel2011]; [Jenkins 2013, MNRAS 434, 2094][jenkins2013])
- **Lagrangian perturbation theory**: the start of a DMO run, to first (Zel'dovich), second or third order, which
  monofonIC works out ([Zel'dovich 1970, A&A 5, 84][zeldovich1970]; [Buchert 1994, MNRAS 267, 811][buchert1994];
  [Bouchet, Colombi, Hivon & Juszkiewicz 1995, A&A 296, 575][bouchet1995]; [Michaux, Hahn, Rampf & Angulo 2021, MNRAS
  500, 663][michaux2021])

## Computing and pictures

- **Delaunay tessellation**: no point lies inside the sphere through a cell's four corners; built one point at a time:
  each new point empties a cavity and is joined to its walls (Delaunay 1934, Izv. Akad. Nauk SSSR 7, 793; [Bowyer
  1981, Comput. J. 24, 162][bowyer1981]; [Watson 1981, Comput. J. 24, 167][watson1981])
- **Static filters**: the sign of a determinant from quick arithmetic counts when it exceeds a proven error bound;
  else exact arithmetic decides ([Devillers & Pion 2003, Proc. ALENEX 2003, 37][devillers2003])
- **One sweep through the box**: finished planes are written and their memory used again ([Isenburg, Liu, Shewchuk &
  Snoeyink 2006, ACM Trans. Graph. 25, 1049][isenburg2006])
- **Even streamlines**: a new line starts where there is room ([Jobard & Lefer 1997, Proc. Visualization in Scientific
  Computing 97, 43][jobard1997])
- **The 3D view**: rays that gather colour and opacity; marching tetrahedra for the caustic skeleton, surface nets for
  the voids ([Levoy 1988, IEEE Comput. Graph. Appl. 8(3), 29][levoy1988]; [Doi & Koide 1991, IEICE Trans. E74,
  214][doi1991]; [Gibson 1998, Proc. MICCAI 98, 888][gibson1998])
- **Colour maps**: magma, inferno, plasma and viridis by Nathaniel Smith and Stéfan van der Walt, viridis also by Eric
  Firing; cividis; coolwarm; and colours of ColorBrewer by Cynthia Brewer and Mark Harrower ([Smith & van der Walt
  2015, Matplotlib colour maps][smithvdwalt2015]; [Nuñez, Anderton & Renslow 2018, PLoS ONE 13, e0199239][nunez2018];
  [Moreland 2009, Advances in Visual Computing, LNCS 5876, 92][moreland2009]; [Harrower & Brewer 2003, Cartogr. J. 40,
  27][harrower2003])

## Simulations and data

- **IllustrisTNG**: the simulations Lamina reads most, with their catalogues, merger trees and definitions of fields
  ([Nelson et al. 2019, Comput. Astrophys. Cosmol. 6, 2][nelson2019])
- **Quijote**: thousands of boxes of 1000 Mpc/h, downloaded with Globus and set up by `lamina quijote`
  ([Villaescusa-Navarro et al. 2020, ApJS 250, 2][quijote2020])
- **CAMELS**: snapshots whose particle IDs give each particle's place on the starting lattice ([Villaescusa-Navarro et
  al. 2021, ApJ 915, 71][camels2021])
- **Gadget**, by Volker Springel and others: the format of snapshots, and Gadget-4 as a solver for DMO runs
  ([Springel, Yoshida & White 2001, New Astron. 6, 79][springel2001]; [Springel 2005, MNRAS 364, 1105][springel2005];
  [Springel, Pakmor, Zier & Reinecke 2021, MNRAS 506, 2871][springel2021])
- **SWIFT**, by Matthieu Schaller and others: a solver for DMO runs ([Schaller et al. 2024, MNRAS 530,
  2378][schaller2024])
- **monofonIC**, by Oliver Hahn, Michaël Michaux, Cornelius Rampf and others: makes the initial conditions of DMO runs
  ([Michaux, Hahn, Rampf & Angulo 2021, MNRAS 500, 663][michaux2021]; [Hahn, Rampf & Uhlemann 2021, MNRAS 503,
  426][hahnrampf2021]; [code](https://bitbucket.org/ohahn/monofonic))
- **N-GenIC**, by Volker Springel: TNG's random field from its seed, and the order of the particle IDs on the starting
  lattice ([Springel 2005, MNRAS 364, 1105][springel2005])
- **CLASS**, by Diego Blas, Julien Lesgourgues and Thomas Tram: the power spectrum that DMO runs start from ([Blas,
  Lesgourgues & Tram 2011, JCAP 07, 034][blas2011])

## Libraries

- **CGAL**: Delaunay tessellations, with the exact numbers of GMP and MPFR ([cgal.org](https://www.cgal.org);
  [gmplib.org](https://gmplib.org); [Fousse, Hanrot, Lefèvre, Pélissier & Zimmermann 2007, ACM Trans. Math. Softw. 33,
  13][fousse2007])
- **HDF5**: snapshots and grids, with h5py by Andrew Collette in Python
  ([hdfgroup.org](https://www.hdfgroup.org/solutions/hdf5/); [h5py.org](https://www.h5py.org))
- **FFTW**, by Matteo Frigo and Steven Johnson: Fourier transforms ([Frigo & Johnson 2005, Proc. IEEE 93,
  216][frigo2005])
- **GNU Scientific Library, Boost, OpenMP and oneTBB**: mathematics, command lines and threads
  ([gnu.org](https://www.gnu.org/software/gsl/); [boost.org](https://www.boost.org); [Dagum & Menon 1998, IEEE Comput.
  Sci. Eng. 5, 46][dagum1998]; [oneTBB](https://github.com/uxlfoundation/oneTBB))
- **zlib, libdeflate, Blosc and Zstandard**: compressed files ([zlib.net](https://zlib.net);
  [libdeflate](https://github.com/ebiggers/libdeflate); [blosc.org](https://www.blosc.org);
  [Zstandard](https://facebook.github.io/zstd/))
- **NumPy, SciPy and Matplotlib**: the Python package and the figures; the analysis makes the same random numbers as
  NumPy (PCG64, by Melissa O'Neill), and the app's own figures follow Matplotlib's layout ([Harris et al. 2020, Nature
  585, 357][harris2020]; [O'Neill 2014, Tech. Rep. HMC-CS-2014-0905, Harvey Mudd College][oneill2014]; [Virtanen et
  al. 2020, Nat. Methods 17, 261][virtanen2020]; [Hunter 2007, Comput. Sci. Eng. 9, 90][hunter2007])
- **Qt**: the app's windows, and the layer that its 3D view draws with ([qt.io](https://www.qt.io))

[abel2012]: https://arxiv.org/abs/1111.3944 "Tracing the dark matter sheet in phase space"
[adhikari2014]: https://doi.org/10.1088/1475-7516/2014/11/019 "Splashback in accreting dark matter halos"
[allgood2006]: https://arxiv.org/abs/astro-ph/0508497 "The shape of dark matter haloes: dependence on mass, redshift, radius and formation"
[aragon2007]: https://arxiv.org/abs/0705.2072 "The multiscale morphology filter: identifying and extracting spatial patterns in the galaxy distribution"
[aragon2007spin]: https://arxiv.org/abs/astro-ph/0610249 "Spin alignment of dark matter halos in filaments and walls"
[arnold1982]: https://doi.org/10.1080/03091928208209001 "The large scale structure of the universe I. General properties. One- and two-dimensional models"
[bagla2002]: https://arxiv.org/abs/astro-ph/9911025 "TreePM: a code for cosmological N-body simulations"
[barneshut1986]: https://doi.org/10.1038/324446a0 "A hierarchical O(N log N) force-calculation algorithm"
[barth1989]: https://doi.org/10.2514/6.1989-366 "The design and application of upwind schemes on unstructured meshes"
[bbks1986]: https://doi.org/10.1086/164143 "The statistics of peaks of Gaussian random fields"
[bentley1975]: https://doi.org/10.1145/361002.361007 "Multidimensional binary search trees used for associative searching"
[bernardeau1996]: https://arxiv.org/abs/astro-ph/9508125 "A new method for accurate velocity statistics estimation"
[bertschinger2001]: https://arxiv.org/abs/astro-ph/0103301 "Multiscale Gaussian random fields and their application to cosmological simulations"
[birdsall1969]: https://doi.org/10.1016/0021-9991%2869%2990058-8 "Clouds-in-clouds, clouds-in-cells physics for many-body plasma simulation"
[blas2011]: https://arxiv.org/abs/1104.2933 "The Cosmic Linear Anisotropy Solving System (CLASS). Part II: Approximation schemes"
[blumenthal1992]: https://doi.org/10.1086/171147 "The largest possible voids"
[bouchet1995]: https://arxiv.org/abs/astro-ph/9406013 "Perturbative Lagrangian approach to gravitational instability"
[bowyer1981]: https://doi.org/10.1093/comjnl/24.2.162 "Computing Dirichlet tessellations"
[boylan2008]: https://arxiv.org/abs/0707.2960 "Dynamical friction and galaxy merging time-scales"
[bryan1998]: https://arxiv.org/abs/astro-ph/9710107 "Statistical properties of X-ray clusters: analytic and numerical comparisons"
[buchert1994]: https://arxiv.org/abs/astro-ph/9309055 "Lagrangian theory of gravitational instability of Friedman-Lemaître cosmologies: a generic third-order model for nonlinear clustering"
[camels2021]: https://arxiv.org/abs/2010.00619 "The CAMELS project: cosmology and astrophysics with machine-learning simulations"
[cautun2011]: https://arxiv.org/abs/1105.0370 "The DTFE public software: The Delaunay Tessellation Field Estimator code"
[cautun2013]: https://arxiv.org/abs/1209.2043 "NEXUS: tracing the cosmic web connection"
[cautun2014]: https://arxiv.org/abs/1401.7866 "Evolution of the cosmic web"
[ceccarelli2013]: https://arxiv.org/abs/1306.5798 "Clues on void evolution - I. Large-scale galaxy distributions around voids"
[chaniotis2004]: https://doi.org/10.1016/j.jcp.2003.11.026 "High order interpolation and differentiation using B-splines"
[chevallier2001]: https://arxiv.org/abs/gr-qc/0009008 "Accelerating universes with scaling dark matter"
[colberg2005]: https://doi.org/10.1111/j.1365-2966.2005.09064.x "Voids in a ΛCDM universe"
[dagum1998]: https://doi.org/10.1109/99.660313 "OpenMP: an industry standard API for shared-memory programming"
[davis1985]: https://doi.org/10.1086/163168 "The evolution of large-scale structure in a universe dominated by cold dark matter"
[devillers2003]: https://inria.hal.science/inria-00344517 "Efficient exact geometric predicates for Delaunay triangulations"
[diemer2014]: https://arxiv.org/abs/1401.1216 "Dependence of the outer density profiles of halos on their mass accretion rate"
[diemer2017]: https://arxiv.org/abs/1703.09712 "The splashback radius of halos from particle dynamics. I. The SPARTA algorithm"
[diemer2017b]: https://doi.org/10.3847/1538-4357/aa79ab "The splashback radius of halos from particle dynamics. II. Dependence on mass, accretion rate, redshift, and cosmology"
[diemer2018]: https://arxiv.org/abs/1712.04512 "COLOSSUS: a Python toolkit for cosmology, large-scale structure, and dark matter halos"
[diemer2020]: https://arxiv.org/abs/2007.10346 "Universal at last? The splashback mass function of dark matter halos"
[doi1991]: https://doi.org/10.1587/e74-d_1_214 "An efficient method of triangulating equi-valued surfaces by using tetrahedral cells"
[doroshkevich1970]: https://doi.org/10.1007/bf01001625 "Spatial structure of perturbations and origin of galactic rotation in fluctuation theory"
[dubinski1991]: https://doi.org/10.1086/170451 "The structure of cold dark matter halos"
[edelsbrunner2002]: https://doi.org/10.1007/s00454-002-2885-2 "Topological persistence and simplification"
[eisenstein1998]: https://arxiv.org/abs/astro-ph/9709112 "Baryonic features in the matter transfer function"
[falck2012]: https://arxiv.org/abs/1201.2353 "ORIGAMI: Delineating Halos Using Phase-space Folds"
[falck2015]: https://arxiv.org/abs/1410.4751 "The persistent percolation of single-stream voids"
[feldbrugge2018]: https://arxiv.org/abs/1703.09598 "Caustic Skeleton & Cosmic Web"
[feldbrugge2024]: https://arxiv.org/abs/2402.16234 "Phase-Space Delaunay Tessellation Field Estimator"
[feng2016]: https://arxiv.org/abs/1603.00476 "FastPM: a new scheme for fast simulations of dark matter and haloes"
[forero2009]: https://doi.org/10.1111/j.1365-2966.2009.14885.x "A dynamical classification of the cosmic web"
[fousse2007]: https://doi.org/10.1145/1236463.1236468 "MPFR: a multiple-precision binary floating-point library with correct rounding"
[frangi1998]: https://doi.org/10.1007/bfb0056195 "Multiscale vessel enhancement filtering"
[frigo2005]: https://doi.org/10.1109/jproc.2004.840301 "The design and implementation of FFTW3"
[gao2005]: https://arxiv.org/abs/astro-ph/0506510 "The age dependence of halo clustering"
[gibson1998]: https://doi.org/10.1007/bfb0056277 "Constrained elastic surface nets: generating smooth surfaces from binary segmented data"
[gingold1977]: https://doi.org/10.1093/mnras/181.3.375 "Smoothed particle hydrodynamics: theory and application to non-spherical stars"
[hahn2007]: https://arxiv.org/abs/astro-ph/0610280 "Properties of dark matter haloes in clusters, filaments, sheets and voids"
[hahn2015]: https://arxiv.org/abs/1404.2280 "The properties of cosmic velocity fields"
[hahn2016]: https://arxiv.org/abs/1501.01959 "An adaptively refined phase-space element method for cosmological simulations and collisionless dynamics"
[hahnabel2011]: https://arxiv.org/abs/1103.6031 "Multi-scale initial conditions for cosmological simulations"
[hahnrampf2021]: https://arxiv.org/abs/2008.09124 "Higher order initial conditions for mixed baryon-CDM simulations"
[hamaus2014]: https://arxiv.org/abs/1403.5499 "Universal density profile for cosmic voids"
[harris2020]: https://arxiv.org/abs/2006.10256 "Array programming with NumPy"
[harrower2003]: https://doi.org/10.1179/000870403235002042 "ColorBrewer.org: an online tool for selecting colour schemes for maps"
[hernquist1989]: https://doi.org/10.1086/191344 "TREESPH: a unification of SPH with the hierarchical tree method"
[hertzsch2026]: https://arxiv.org/abs/2604.18209 "Galaxy Populations in the IllustrisTNG Caustic Skeleton"
[hidding2014]: https://arxiv.org/abs/1311.7134 "The Zel'dovich approximation: key to understanding cosmic web complexity"
[hockney1981]: https://doi.org/10.1201/9780367806934 "Computer Simulation Using Particles"
[hunter2007]: https://doi.org/10.1109/mcse.2007.55 "Matplotlib: a 2D graphics environment"
[isenburg2006]: https://doi.org/10.1145/1141911.1141992 "Streaming computation of Delaunay triangulations"
[jenkins2013]: https://doi.org/10.1093/mnras/stt1154 "A new way of setting the phases for cosmological multiscale Gaussian initial conditions"
[jennings2013]: https://arxiv.org/abs/1304.6087 "The abundance of voids and the excursion set formalism"
[jobard1997]: https://doi.org/10.1007/978-3-7091-6876-9_5 "Creating evenly-spaced streamlines of arbitrary density"
[katz1993]: https://doi.org/10.1086/172935 "Hierarchical galaxy formation: overmerging and the formation of an X-ray cluster"
[kennel2004]: https://arxiv.org/abs/physics/0408067 "KDTREE 2: Fortran 95 and C++ software to efficiently search for near neighbors in a multi-dimensional Euclidean space"
[lavaux2012]: https://arxiv.org/abs/1110.0345 "Precision cosmography with stacked voids"
[levoy1988]: https://doi.org/10.1109/38.511 "Display of surfaces from volume data"
[lewis2000]: https://arxiv.org/abs/astro-ph/9911177 "Efficient computation of cosmic microwave background anisotropies in closed Friedmann-Robertson-Walker models"
[linder2003]: https://arxiv.org/abs/astro-ph/0208512 "Exploring the expansion history of the universe"
[lucy1977]: https://doi.org/10.1086/112164 "A numerical approach to the testing of the fission hypothesis"
[matheron1963]: https://doi.org/10.2113/gsecongeo.58.8.1246 "Principles of geostatistics"
[michaux2021]: https://arxiv.org/abs/2008.09588 "Accurate initial conditions for cosmological N-body simulations: minimizing truncation and discreteness errors"
[monaghan1985]: https://ui.adsabs.harvard.edu/abs/1985A%26A...149..135M/abstract "A refined particle method for astrophysical problems"
[more2015]: https://arxiv.org/abs/1504.05591 "The splashback radius as a physical halo boundary and the growth of halo mass"
[moreland2009]: https://doi.org/10.1007/978-3-642-10520-3_9 "Diverging color maps for scientific visualization"
[nelson2019]: https://arxiv.org/abs/1812.05609 "The IllustrisTNG simulations: public data release"
[neyrinck2008]: https://arxiv.org/abs/0712.3049 "ZOBOV: a parameter-free void-finding algorithm"
[nunez2018]: https://arxiv.org/abs/1712.01662 "Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data"
[oman2013]: https://arxiv.org/abs/1301.6757 "Disentangling satellite galaxy populations using orbit tracking in simulations"
[oneil2021]: https://arxiv.org/abs/2012.00025 "The splashback boundary of haloes in hydrodynamic simulations"
[oneill2014]: https://www.pcg-random.org/paper.html "PCG: a family of simple fast space-efficient statistically good algorithms for random number generation"
[peebles1969]: https://doi.org/10.1086/149876 "Origin of the angular momentum of galaxies"
[platen2007]: https://arxiv.org/abs/0706.2788 "A cosmic watershed: the WVF void detection technique"
[platen2008]: https://arxiv.org/abs/0711.2480 "Alignment of voids in the cosmic web"
[pollina2017]: https://arxiv.org/abs/1610.06176 "On the linearity of tracer bias around voids"
[pontzen2016]: https://arxiv.org/abs/1511.04090 "Inverted initial conditions: exploring the growth of cosmic structure and voids"
[porciani2002]: https://arxiv.org/abs/astro-ph/0105123 "Testing tidal-torque theory - I. Spin amplitude and direction"
[powell2015]: https://arxiv.org/abs/1412.4941 "An exact general remeshing scheme applied to physically conservative voxelization"
[power2003]: https://arxiv.org/abs/astro-ph/0201544 "The inner structure of ΛCDM haloes - I. A numerical convergence study"
[quijote2020]: https://arxiv.org/abs/1909.05273 "The Quijote simulations"
[rodriguez2015]: https://arxiv.org/abs/1502.01339 "The merger rate of galaxies in the Illustris simulation: a comparison with observations and semi-empirical models"
[rybicki1992]: https://doi.org/10.1086/171845 "Interpolation, realization, and reconstruction of noisy, irregularly sampled data"
[schaap2000]: https://arxiv.org/abs/astro-ph/0011007 "Continuous fields and discrete samples: reconstruction through Delaunay tessellations"
[schaap2007]: https://research.rug.nl/en/publications/dtfe-the-delaunay-tessellation-field-estimator/ "DTFE: the Delaunay Tessellation Field Estimator"
[schaller2024]: https://arxiv.org/abs/2305.13380 "SWIFT: a modern highly parallel gravity and smoothed particle hydrodynamics solver for astrophysical and cosmological applications"
[sefusatti2016]: https://arxiv.org/abs/1512.07295 "Accurate estimators of correlation functions in Fourier space"
[shandarin2012]: https://arxiv.org/abs/1111.2366 "Cosmic web, multistream flows, and tessellations"
[sheth2004]: https://arxiv.org/abs/astro-ph/0311260 "A hierarchy of voids: much ado about nothing"
[shethtormen2004]: https://doi.org/10.1111/j.1365-2966.2004.07733.x "On the environmental dependence of halo formation"
[shim2021]: https://arxiv.org/abs/2012.03511 "Identification of cosmic voids as massive cluster counterparts"
[skeleton2510]: https://arxiv.org/abs/2510.02419 "A New Recipe for Caustic Pancakes: On the Reality of Walls in the Cosmic Web"
[smith2003]: https://arxiv.org/abs/astro-ph/0207664 "Stable clustering, the halo model and non-linear cosmological power spectra"
[smithvdwalt2015]: https://bids.github.io/colormap/ "A better default colormap for matplotlib"
[sousbie2011]: https://arxiv.org/abs/1009.4015 "The persistent cosmic web and its filamentary structure - I. Theory and implementation"
[springel2001]: https://arxiv.org/abs/astro-ph/0003162 "GADGET: a code for collisionless and gasdynamical cosmological simulations"
[springel2005]: https://arxiv.org/abs/astro-ph/0505010 "The cosmological simulation code GADGET-2"
[springel2021]: https://arxiv.org/abs/2010.03567 "Simulating cosmic structure formation with the GADGET-4 code"
[stopyra2021]: https://arxiv.org/abs/2007.14395 "How to build a catalogue of linearly evolving cosmic voids"
[subfind2001]: https://arxiv.org/abs/astro-ph/0012055 "Populating a cluster of galaxies - I. Results at z = 0"
[sutter2014]: https://arxiv.org/abs/1403.7525 "The life and death of cosmic voids"
[sutter2015]: https://doi.org/10.1016/j.ascom.2014.10.002 "VIDE: The Void IDentification and Examination toolkit"
[takahashi2012]: https://arxiv.org/abs/1208.2701 "Revising the halofit model for the nonlinear matter power spectrum"
[tormen1997]: https://arxiv.org/abs/astro-ph/9603132 "The structure and dynamical evolution of dark matter haloes"
[vdwschaap2009]: https://arxiv.org/abs/0708.1441 "The Cosmic Web: Geometric Analysis"
[virtanen2020]: https://arxiv.org/abs/1907.10121 "SciPy 1.0: fundamental algorithms for scientific computing in Python"
[vogelsberger2009]: https://arxiv.org/abs/0906.4341 "Caustics in growing cold dark matter haloes"
[voronoi1908]: https://doi.org/10.1515/crll.1908.134.198 "Nouvelles applications des paramètres continus à la théorie des formes quadratiques"
[watson1981]: https://doi.org/10.1093/comjnl/24.2.167 "Computing the n-dimensional Delaunay tessellation with application to Voronoi polytopes"
[white1984]: https://doi.org/10.1086/162573 "Angular momentum growth in protogalaxies"
[wojtak2016]: https://arxiv.org/abs/1602.08541 "Voids in cosmological simulations over cosmic time"
[zeldovich1970]: https://ui.adsabs.harvard.edu/abs/1970A%26A.....5...84Z/abstract "Gravitational instability: an approximate theory for large density perturbations"
[zemp2011]: https://arxiv.org/abs/1107.5582 "On determining the shape of matter distributions"
