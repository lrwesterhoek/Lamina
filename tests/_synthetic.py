"""Snapshot folders with grids made by hand, for the suites whose answer is known."""
from pathlib import Path

import numpy as np

SUFFIX = {"density": "a_den", "velocity": "a_vel", "streams": "a_streams", "hidden_streams": "a_hidden_streams", "fold_class": "causticClass"}


def snapshot(folder, z, box_mpc, prefix="ps_output", **grids):
    """folder/combined_<snap>.hdf5, a header of h-free lengths, with the grids by name as 32-bit files beside it; velocities in
    km/s (a snapshot holds them over sqrt(a)). The path that lamina takes."""
    import h5py
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n = len(next(iter(grids.values()))) if grids else 0
    with h5py.File(folder / f"combined_{folder.name.split('_')[-1]}.hdf5", "w") as f:
        h = f.create_group("Header").attrs
        h["BoxSize"], h["Redshift"], h["HubbleParam"], h["HFreeUnits"] = box_mpc * 1000.0, float(z), 0.6774, 1
        h["NumPart_ThisFile"], h["MassTable"] = np.array([0, n ** 3, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])
    for name, g in grids.items():
        (np.asarray(g) * (np.sqrt(1 + z) if name == "velocity" else 1)).astype(np.float32).tofile(folder / f"{prefix}.{SUFFIX[name]}")
    return folder / prefix


def offsets(n, centre):
    """(3, n, n, n): each cell's way from the cell 'centre' in cells, the shorter way around a periodic grid."""
    d = np.indices((n, n, n)).astype(float) - np.asarray(centre, float).reshape(3, 1, 1, 1)
    return d - n * np.rint(d / n)


def tophats(n, voids):
    """rho / rho_bar = 1 with, per (centre cell, [(r_in, r_out, rho), ...]), shells of other densities around the cell."""
    rho = np.ones((n, n, n))
    for c, layers in voids:
        r = np.sqrt((offsets(n, c) ** 2).sum(axis=0))
        for r_in, r_out, value in layers:
            rho[(r >= r_in) & (r < r_out)] = value
    return rho


def dips(n, voids, wave=0.1):
    """rho whose only minima are the voids, (centre cell, width in cells, depth) of Gaussian dips: on a wave around the box that is
    lowest at the first one. A void of negative depth is a peak."""
    rho = 1 + wave * sum(1 - np.cos(2 * np.pi * x / n) for x in offsets(n, voids[0][0])) / 3
    for c, w, depth in voids:
        rho -= depth * np.exp(-0.5 * (offsets(n, c) ** 2).sum(axis=0) / w ** 2)
    return rho


def flows(n, voids):
    """(n, n, n, 3): per (centre cell, slope, reach in cells) a radial flow v = slope r within the reach, 0 beyond."""
    v = np.zeros((n, n, n, 3))
    for c, slope, reach in voids:
        d = offsets(n, c)
        inside = (d ** 2).sum(axis=0) < reach ** 2
        v[inside] += slope * np.moveaxis(d, 0, -1)[inside]
    return v


def fixed_r_table(path, sigma, box, z, r, at):
    """What 'lamina population --fixed-r' writes of one sample: void radii and centres in Mpc, found at the smoothing length sigma."""
    import h5py
    with h5py.File(path, "w") as f:
        f.attrs.update(format="lamina-void-population-1", sigma_mpc=float(sigma), box_mpc=float(box), redshift=float(z),
                       fixed_r_n_resolved=len(r), fixed_r_n_never_below=0, fixed_r_n_capped=0)
        f["fixed_r_r_mpc"], f["fixed_r_pos_mpc"] = np.asarray(r, float), np.asarray(at, float).reshape(-1, 3)
