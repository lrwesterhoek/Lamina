"""The halo tracker as plot_halo_tracking.py ran it before 'lamina halos' (its track_one and add_environment, and the
selection, header and merger part of its main, unchanged): the reference tests/py_lamina_halos_test.py checks lamina's
table against. It reads the trees, group catalogues, snapshot chunks and grids through dtfelib (trees.TreeSet,
groupcat, environment)."""

import h5py
import numpy as np

from dtfelib.trees import TreeSet
from dtfelib import groupcat as gc
from dtfelib import environment as env
from dtfelib.fields import unit_cos

BRANCH_FIELDS = ["SubhaloMass", "SubhaloPos", "SubhaloHalfmassRad", "SubhaloSpin",
                 "Group_R_Crit200", "SubhaloID", "FirstSubhaloInFOFGroupID", "SubhaloGrNr"]

ENV_FIELDS = ("density", "tweb", "vweb")


def track_one(ts: TreeSet, sim: str, snap0: int, subfind0: int, hubble: float,
              box_ckpc_h: float, ztab: dict, max_particles: int = 2_000_000) -> dict:
    br = ts.main_branch(snap0, subfind0, BRANCH_FIELDS)
    n = br["SnapNum"].size

    z = np.array([ztab.get(int(s), np.nan) for s in br["SnapNum"]])
    central = br["FirstSubhaloInFOFGroupID"] == br["SubhaloID"]

    out = {
        "snap": br["SnapNum"].astype(int),
        "redshift": z,
        "subfind_id": br["SubfindID"].astype(int),
        "central": central,
        "mass_msun": br["SubhaloMass"] * 1e10 / hubble,
        "r_half_ckpc": br["SubhaloHalfmassRad"] / hubble,
        "r200c_ckpc": np.where(central, br["Group_R_Crit200"], np.nan) / hubble,
    }

    b_over_a = np.full(n, np.nan)
    c_over_a = np.full(n, np.nan)
    triax = np.full(n, np.nan)
    axes = np.full((n, 3, 3), np.nan)
    shape_snaps, missing = [], []
    for i in range(n):
        s, sid = int(br["SnapNum"][i]), int(br["SubfindID"][i])
        try:
            coords = gc.read_subhalo_coordinates(sim, s, sid, max_particles=max_particles)
            if coords.shape[0] < 50:
                continue
            sh = gc.shape_from_coords(coords, br["SubhaloPos"][i], box_ckpc_h)
            b_over_a[i], c_over_a[i], triax[i] = sh["b_over_a"], sh["c_over_a"], sh["triaxiality"]
            axes[i] = sh["axes"]
            shape_snaps.append(s)
        except (FileNotFoundError, IOError):
            missing.append(s)

    out.update({"b_over_a": b_over_a, "c_over_a": c_over_a, "triaxiality": triax})
    ref_axis = axes[0, 0] if np.isfinite(axes[0]).all() else None
    out["major_axis_cos"] = np.array([
        unit_cos(axes[i, 0], ref_axis) if ref_axis is not None and np.isfinite(axes[i]).all()
        else np.nan for i in range(n)])
    spin = br["SubhaloSpin"]
    out["spin_cos"] = np.array([unit_cos(spin[i], spin[0]) for i in range(n)])
    out["pos_ckpc_h"] = np.asarray(br["SubhaloPos"], dtype=np.float64)
    out["_shape_snaps"], out["_missing"] = sorted(shape_snaps), sorted(set(missing))
    return out


def add_environment(tracks: dict, sim: str, method: str, prefix=None, averaged: bool = True, mean_field: bool = True):
    for t in tracks.values():
        for name in ENV_FIELDS:
            t[f"env_{name}"] = np.full(t["snap"].size, np.nan)

    all_snaps = sorted({int(s) for t in tracks.values() for s in t["snap"]}, reverse=True)
    sampled, skipped = [], []
    for s in all_snaps:
        where = [(sid, i) for sid, t in tracks.items() for i in np.nonzero(t["snap"] == s)[0]]
        pos = np.array([tracks[sid]["pos_ckpc_h"][i] for sid, i in where])
        try:
            smp = env.sample_fields_at(sim, s, pos, ENV_FIELDS, method=method, averaged=averaged, prefix=prefix,
                                       mean_field=mean_field)
        except (FileNotFoundError, ValueError):
            skipped.append(s)
            continue
        sampled.append(s)
        for k, (sid, i) in enumerate(where):
            for name in ENV_FIELDS:
                tracks[sid][f"env_{name}"][i] = smp[name][k]
    return sampled, skipped


def run(sim: str, snap: int = 99, subhalos=None, top: int = 5, min_ratio: float = 0.1, environment: bool = True,
        method: str = "auto", prefix=None, raw: bool = False, mean_field: bool = True, max_particles: int = 2_000_000):
    """plot_halo_tracking.main's numbers: ({subfind0: track}, hubble, box, sampled, skipped, not_tracked)."""
    ts = TreeSet(sim)
    ztab = gc.redshift_table(sim)
    try:
        hd = gc.header(sim, snap)
        hubble, box = hd["hubble"], hd["box_ckpc_h"]
    except FileNotFoundError:
        snapdirs = sorted(gc.sim_dir(sim).glob("snapdir_*/snap_*.hdf5")) or \
                   sorted(gc.sim_dir(sim).glob("snapdir_*/combined_*.hdf5"))
        with h5py.File(snapdirs[0], "r") as f:
            hubble = float(f["Header"].attrs["HubbleParam"])
            box = float(f["Header"].attrs["BoxSize"])
            if "combined" in snapdirs[0].name:
                box *= hubble
    subs = subhalos or ts.subhalos_at(snap, n=top).tolist()
    tracks, lost = {}, []
    for sid in subs:
        try:
            t = track_one(ts, sim, snap, int(sid), hubble, box, ztab, max_particles=max_particles)
        except KeyError:
            lost.append(int(sid))
            continue
        ev = ts.mergers_along_branch(snap, int(sid), min_ratio=min_ratio)
        if ev["snap"].size:
            use_z = np.isfinite(t["redshift"]).any()
            t["merger_x"] = np.array([ztab.get(int(s), np.nan) for s in ev["snap"]]) \
                if use_z else ev["snap"].astype(float)
            t["merger_ratio"] = ev["ratio"]
        else:
            t["merger_x"], t["merger_ratio"] = np.empty(0), np.empty(0)
        t["_merger_events"] = ev
        tracks[int(sid)] = t
    sampled = skipped = []
    if tracks and environment:
        sampled, skipped = add_environment(tracks, sim, method, prefix=prefix, averaged=not raw, mean_field=mean_field)
    return tracks, hubble, box, sampled, skipped, lost, subs
