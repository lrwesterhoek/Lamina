"""The void tracker as plot_void_tracking.py ran it before 'lamina track' (its new_track, read_void,
track_voids_trees, track_voids_particles and summary_bands, unchanged): the reference tests/py_lamina_track_test.py checks lamina's
tracks against, on lamina's catalogues."""

import numpy as np

from dtfelib import config
from dtfelib import pipeline
from dtfelib import catalog as C
from dtfelib import voids as V
from dtfelib import lagrangian as L
from dtfelib.gridtools import unit_cos


TRACK_KEYS = ("r_v", "r_eff", "e", "p", "ell", "prol", "delta_min", "axis_cos", "a", "b", "c", "match_dist_mpc")


def new_track(snaps, ztab):
    """The empty per-snapshot record of one tracked void (snapshots descending)."""
    t = {q: np.full(len(snaps), np.nan) for q in TRACK_KEYS}
    t["snap"] = np.array(snaps)
    t["redshift"] = np.array([ztab.get(s, np.nan) for s in snaps])
    t["n_tracers"] = np.zeros(len(snaps))
    t["tree_identity"] = np.zeros(len(snaps), dtype=bool)
    t["well_resolved"] = np.zeros(len(snaps), dtype=bool)
    return t


def read_void(t, i, cat, n, j, ref_axis):
    """Fill snapshot i of track t from catalogue row j (the void's size, shape, depth and orientation)."""
    t["well_resolved"][i] = bool(cat["well_resolved"][j])
    t["e"][i], t["p"][i] = cat["bbks_params"][j]
    t["delta_min"][i] = cat["delta_values"][j]
    t["r_v"][i] = C.r_v_mpc(cat)[j]
    # sizes/orientation from the SAME fit formula as the catalog, but without the
    # resolution gate (config.ELLIPSOID_CUT_RULES): shallow high-z proto-voids exceed its max axis
    # and would otherwise vanish from the track; well_resolved records the gate.
    fit = pipeline.ellipsoid_fit_one(cat["eigenvalues"][j], cat["eigenvectors"][j], config.BOX_SIZE / n)
    if fit is not None:
        a, b, c = fit["semi_axes"]
        t["a"][i], t["b"][i], t["c"][i] = a, b, c
        t["r_eff"][i] = float((a * b * c) ** (1.0 / 3.0))
        t["ell"][i] = fit["ell"]
        t["prol"][i] = fit["prol"]
        t["axis_cos"][i] = unit_cos(fit["orientation"][:, 0], ref_axis)


def track_voids_trees(cat0, n0, picked, catalogs, ts, pool_frac, pool_ids, box_ckpc_h, ztab, args):
    """Follow the reference voids 'picked' (rows of cat0, snapshot args.snap) along merger-tree tracers and read
    them from 'catalogs' ({snap: (cat, n)}) at every snapshot: [(k, track, r_eff0, extra npz fields)]. 'ts' is
    anything with TreeSet.main_branch; split out of main so the tracker runs on synthetic trees."""
    out = []
    for k, i0 in enumerate(picked):
        center0 = (cat0["coords"][i0] + 0.5) / n0
        semi0 = cat0["semi_axes"][i0]
        r_eff0 = float(np.prod(semi0) ** (1.0 / 3.0))
        r_v0 = float(C.r_v_mpc(cat0)[i0])                 # NaN: no R_v (an older catalogue without it)
        ref_axis = cat0["orientations"][i0][:, 0]
        r_sel_frac = args.sel_factor * semi0.max() / config.BOX_SIZE
        idx = V.select_tracers(pool_frac, center0, r_sel_frac, args.max_tracers)
        print(f"\nvoid {k}: centre frac {np.round(center0,3)}  delta_min {cat0['delta_values'][i0]:.2f}  "
              f"R_v {r_v0:.2f} Mpc  R_eff {r_eff0:.2f} Mpc  e {cat0['bbks_params'][i0,0]:.3f}  p {cat0['bbks_params'][i0,1]:+.3f}"
              f"  -> {idx.size} tracers within {r_sel_frac*config.BOX_SIZE:.1f} Mpc")
        if idx.size < args.min_tracers:
            print("   too few tracers; skipping (raise --sel-factor or lower --min-mass)")
            continue

        branches = V.tracer_branches(ts, args.snap, pool_ids[idx], box_ckpc_h)
        centers = V.track_center(branches, args.snap, center0, args.min_tracers)
        earliest = min(centers)
        n_tr = {s: sum(1 for b in branches.values() if s in b) for s in centers}
        print(f"   {len(branches)} branches walked; tree-tracked centre over snaps "
              f"{earliest}..{max(centers)}; frozen-identity fallback below snap {earliest}")

        # ---- 3. read the void from the PIPELINE CATALOG at every field snapshot --------
        snaps = sorted(set(catalogs) | set(centers), reverse=True)
        t = new_track(snaps, ztab)
        t["n_tracers"] = np.array([n_tr.get(s, 0) for s in snaps], dtype=float)
        t["tree_identity"] = np.array([s >= earliest for s in snaps])
        match_frac = args.match_factor * r_eff0 / config.BOX_SIZE
        missed = []
        for i, s in enumerate(snaps):
            if s not in catalogs:
                continue
            cat, n = catalogs[s]
            center = centers.get(s, centers[earliest])       # frozen identity before `earliest`
            j, dist = V.match_catalog_void(cat, center, n, match_frac)
            if j is None:
                missed.append((s, dist))
                continue
            t["match_dist_mpc"][i] = dist * config.BOX_SIZE
            read_void(t, i, cat, n, j, ref_axis)

        got = np.isfinite(t["e"])
        zs = t["redshift"][got]
        print(f"   matched to catalog voids at {int(got.sum())}/{len(catalogs)} field snapshots "
              f"(z = {np.nanmax(zs):.2f} .. {np.nanmin(zs):.2f})"
              + (f"; no match within {args.match_factor}*R_eff at snaps {[s for s,_ in missed]}"
                 if missed else ""))
        out.append((k, t, r_eff0, {"center0_frac": center0, "catalog_index0": i0}))
    return out


def track_voids_particles(vsnaps, n_voids, ztab, links=None):
    """Follow the deepest 'n_voids' distinct resolved voids of the LAST of 'vsnaps' (lagrangian.VoidSnapshot,
    ascending in time) back by their matter: at each earlier snapshot the void is the one that gave its successor
    the most member particles (lagrangian.main_progenitor)."""
    ref = vsnaps[-1]
    order = np.argsort(np.asarray(ref.cat["delta_values"], float)[ref.rows])[:n_voids]
    if links is None:
        links = []
        tag = L.link_tag(vsnaps[-1].method, vsnaps[-1].prefix)    # the census's link files (plot_void_fate)
        for a, b in zip(vsnaps[:-1], vsnaps[1:]):
            # b's pool streamed, never held; its followed members kept for b -> next, but not at the end
            links.append(L.cached_link(a, b, tag, keep_prog=b is not vsnaps[-1]))
            a.drop_members()
            b.drop_members(keep_prog=True)
        vsnaps[-1].drop_members()
    for lk, b in zip(links, vsnaps[1:]):
        # the followed voids lead the pool: the tracker's sample indices address the link's descendants directly
        assert lk.n_followed() >= b.rows.size, f"link to snap {b.snap}: its descendants are not b's pool"
    back = [L.main_progenitor(lk) for lk in links]          # back[i]: vsnaps[i+1] -> vsnaps[i]
    snaps = [v.snap for v in reversed(vsnaps)]
    out = []
    for k, q0 in enumerate(order):
        i0 = int(ref.rows[q0])
        ref_axis = ref.cat["orientations"][i0][:, 0]
        semi0 = ref.cat["semi_axes"][i0]
        r_eff0 = float(np.prod(semi0) ** (1.0 / 3.0))
        t = new_track(snaps, ztab)
        t["link_frac"] = np.full(len(snaps), np.nan)
        t["catalog_row"] = np.full(len(snaps), -1)
        q = int(q0)
        for i, v in enumerate(reversed(vsnaps)):            # i = 0 is the reference snapshot
            if q < 0:
                break
            if i > 0:
                prog, frac = back[len(vsnaps) - 1 - i]
                q, share = int(prog[q]), float(frac[q])
                if q < 0:
                    break
                t["link_frac"][i] = share
            j = int(v.rows[q])
            t["catalog_row"][i] = j
            t["tree_identity"][i] = True                     # identity by matter: never frozen
            read_void(t, i, v.cat, v.n, j, ref_axis)
        reached = t["snap"][t["catalog_row"] >= 0]
        print(f"void {k}: row {i0}, delta_min {ref.cat['delta_values'][i0]:.2f}, R_v {t['r_v'][0]:.2f} Mpc: "
              f"followed by its particles back to snap {reached.min()}")
        out.append((k, t, r_eff0, {"center0_frac": (ref.cat["coords"][i0] + 0.5) / ref.n, "catalog_index0": i0}))
    return out


BAND_MIN_VOIDS = 6


def summary_bands(summary, key):
    """(snaps descending, 1+z, 16/50/84 percentiles (3, n)) of one tracked quantity over the voids, per snapshot
    (NaN where fewer than half the voids, or fewer than 3, have it: a median of the few survivors is no median)."""
    snaps = sorted({int(s) for _k, t in summary for s in t["snap"]}, reverse=True)
    z = np.full(len(snaps), np.nan)
    vals = np.full((len(summary), len(snaps)), np.nan)
    for r, (_k, t) in enumerate(summary):
        for i, s in enumerate(t["snap"]):
            c = snaps.index(int(s))
            vals[r, c] = t[key][i]
            z[c] = t["redshift"][i]
    pct = np.full((3, len(snaps)), np.nan)
    for c in range(len(snaps)):
        v = vals[:, c][np.isfinite(vals[:, c])]
        if v.size >= max(3, len(summary) // 2):
            pct[:, c] = np.percentile(v, (16, 50, 84))
    return np.array(snaps), 1.0 + z, pct
