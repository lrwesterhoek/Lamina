#!/usr/bin/env python3
"""Tests for ./lamina void-halos (src/analysis/tools/tool_voidhalos.cc, halocat.cc) against a NumPy reference
(tests/_void_halos_ref.py) on a synthetic simulation: a lognormal density grid with its snapshot header, FoF groups and
subhalos placed where the density is high (a group catalogue in two raw-unit chunks, a merged h-free copy, and the same
halos in SubLink trees beside rows of another snapshot):
  * the void sample, the shell counts and their box-mean expectation per mass bin, the matter in the same shells, the
    stacks with their bootstrap bands, the per-shell bias and its linear fit, the census beside the random spheres, the
    nearest massive halos, the mass function inside the voids and each halo's nearest void;
  * the halos read alike from the catalogue chunks, the merged catalogue and the trees (groups, centrals, subhalos);
  * the options (kinds, masses, thresholds, bins, radii, samples) and the refusals;
  * plot_void_halos.py drawing the table.
Usage:  python3 tests/py_lamina_void_halos_test.py            (exit 0 = pass; ./lamina is built with 'make lamina')"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_void_halos_", paths=("python", "python/plot", "tests"), mpl_agg=True))
os.environ.pop("LAMINA_VOID_GATE", None)
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
N, BOX, Z, H = 64, 64.0, 0.5, 0.6774
DATA = TMP / "data"
SIM = DATA / "HALO-Dark"
SIM2 = DATA / "HALO2-Dark"            # the same halos in a merged (h-free) catalogue
SNAP = 50
MP_RAW = 1.0 * H                      # 1e10 Msun/h per particle: 1e10 Msun
SMOOTH = "2.0"

import _void_halos_ref as ref        # noqa: E402


def write_header(f, h_free):
    import h5py   # noqa: F401
    hd = f.create_group("Header")
    hd.attrs["BoxSize"] = BOX * 1000.0 if h_free else BOX * 1000.0 * H
    hd.attrs["Redshift"] = Z
    hd.attrs["HubbleParam"] = H
    hd.attrs["Time"] = 1.0 / (1.0 + Z)
    if h_free:
        hd.attrs["HFreeUnits"] = H
    return hd


def make_sim():
    import h5py
    from scipy import ndimage
    rng = np.random.default_rng(11)
    g = ndimage.gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap")
    rho = np.exp(1.6 * g / g.std())
    rho = (rho / rho.mean()).astype(np.float32)
    for sim in (SIM, SIM2):
        for snap in (SNAP, 67):
            sd = sim / f"snapdir_{snap:03d}"
            sd.mkdir(parents=True)
            rho.tofile(sd / "ps_output.a_den")
            with h5py.File(sd / f"combined_{snap:03d}.hdf5", "w") as f:
                hd = write_header(f, True)
                hd.attrs["NumPart_ThisFile"] = np.array([0, N ** 3, 0, 0, 0, 0], dtype=np.int64)
                hd.attrs["MassTable"] = np.array([0, 1.0, 0, 0, 0, 0])
    # groups where the density is high: cells drawn with weight rho^3, jittered inside the cell
    w = rho.astype(np.float64).ravel() ** 3
    ng = 600
    cells = rng.choice(N ** 3, size=ng, p=w / w.sum())
    ijk = np.stack(np.unravel_index(cells, (N, N, N)), axis=1)
    cell = BOX / N
    gpos_mpc = (ijk + rng.random((ng, 3))) * cell
    glen = np.floor(20 * (1 - rng.random(ng)) ** (-1.0 / 0.9)).astype(np.int64)
    glen = np.minimum(glen, 40000)
    gpos = (gpos_mpc * 1000.0 * H).astype(np.float32)                   # ckpc/h
    gmass = (glen * MP_RAW).astype(np.float32)
    m200c = (0.8 * gmass).astype(np.float32)
    m200c[rng.random(ng) < 0.05] = 0.0                                    # a few groups without an M200c
    m200c[np.flatnonzero((glen >= 100) & (m200c > 0))[:3]] = np.float32(1e-10)   # and some with one below a particle's
    m200m = (1.1 * m200c).astype(np.float32)
    # subhalos: the central at the group's position with 80%, up to two satellites nearby
    sub_pos, sub_len, sub_grnr, first = [], [], [], []
    for gi in range(ng):
        first.append(len(sub_len))
        nsat = int(rng.integers(0, 3))
        cl = int(glen[gi] * 0.8) if nsat else int(glen[gi] * 0.95)
        sub_pos.append(gpos[gi])
        sub_len.append(cl)
        sub_grnr.append(gi)
        for _ in range(nsat):
            off = (rng.standard_normal(3) * 300.0).astype(np.float32)
            sub_pos.append(((gpos[gi] + off) % np.float32(BOX * 1000.0 * H)).astype(np.float32))
            sub_len.append(max(1, int(glen[gi] * 0.08)))
            sub_grnr.append(gi)
    sub_pos = np.array(sub_pos, np.float32)
    sub_len = np.array(sub_len, np.int64)
    sub_grnr = np.array(sub_grnr, np.int64)
    sub_mass = (sub_len * MP_RAW).astype(np.float32)
    first = np.array(first, np.int64)
    ns = len(sub_len)
    G = dict(GroupPos=gpos, GroupLen=glen.astype(np.int32), GroupMass=gmass, Group_M_Crit200=m200c,
             Group_M_Mean200=m200m, GroupFirstSub=first.astype(np.int32),
             GroupLenType=np.stack([np.zeros(ng, np.int32), glen.astype(np.int32)] + [np.zeros(ng, np.int32)] * 4, 1))
    S = dict(SubhaloPos=sub_pos, SubhaloLen=sub_len.astype(np.int32), SubhaloMass=sub_mass,
             SubhaloGrNr=sub_grnr.astype(np.int32))
    # the catalogue in two raw chunks (groups and subhalos split at different places)
    gd = SIM / f"groups_{SNAP:03d}"
    gd.mkdir()
    for k, (gs, ss) in enumerate(((slice(0, ng // 3), slice(0, ns // 2)), (slice(ng // 3, ng), slice(ns // 2, ns)))):
        with h5py.File(gd / f"fof_subhalo_tab_{SNAP:03d}.{k}.hdf5", "w") as f:
            write_header(f, False)
            g, s = f.create_group("Group"), f.create_group("Subhalo")
            for name, v in G.items():
                g[name] = v[gs]
            for name, v in S.items():
                s[name] = v[ss]
    # the merged h-free copy (lamina merge divides lengths and masses by h, marking each with divided_by_h)
    gd2 = SIM2 / f"groups_{SNAP:03d}"
    gd2.mkdir()
    hdiv = {"GroupPos", "GroupMass", "Group_M_Crit200", "Group_M_Mean200", "SubhaloPos", "SubhaloMass"}
    with h5py.File(gd2 / f"combined_fof_subhalo_tab_{SNAP:03d}.hdf5", "w") as f:
        write_header(f, True)
        for grp, cols in (("Group", G), ("Subhalo", S)):
            gg = f.create_group(grp)
            for name, v in cols.items():
                if name in hdiv:
                    d = gg.create_dataset(name, data=(v.astype(np.float64) / H).astype(v.dtype))
                    d.attrs["divided_by_h"] = H
                else:
                    gg[name] = v
    # the trees: every subhalo at snapshot 50 (with its group's columns) between rows of snapshot 49
    rows = []
    for s in range(ns):
        gi = sub_grnr[s]
        rows.append(dict(SnapNum=SNAP, SubfindID=s, SubhaloGrNr=gi, SubhaloPos=sub_pos[s], SubhaloLen=sub_len[s],
                         SubhaloMass=sub_mass[s], GroupPos=gpos[gi], GroupLen=glen[gi], GroupMass=gmass[gi],
                         Group_M_Crit200=m200c[gi], Group_M_Mean200=m200m[gi], central=first[gi] == s, first=first[gi]))
        rows.append(dict(SnapNum=49, SubfindID=s, SubhaloGrNr=gi, SubhaloPos=sub_pos[s], SubhaloLen=sub_len[s],
                         SubhaloMass=sub_mass[s], GroupPos=gpos[gi], GroupLen=glen[gi], GroupMass=gmass[gi],
                         Group_M_Crit200=m200c[gi], Group_M_Mean200=m200m[gi], central=False, first=first[gi]))
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    sid = np.arange(len(rows), dtype=np.int64) + 1000
    first_id = {}
    for r, i in zip(rows, sid):
        if r["SnapNum"] == SNAP and r["central"]:
            first_id[r["SubhaloGrNr"]] = i
    td = SIM / "Merger Trees"
    td.mkdir()
    with h5py.File(td / "tree_extended.0.hdf5", "w") as f:
        f["SubhaloID"] = sid
        f["FirstSubhaloInFOFGroupID"] = np.array([first_id[r["SubhaloGrNr"]] if r["SnapNum"] == SNAP else -1
                                                  for r in rows], np.int64)
        for k, dt in (("SnapNum", np.int16), ("SubfindID", np.int64), ("SubhaloGrNr", np.int32),
                      ("SubhaloLen", np.int32), ("GroupLen", np.int32)):
            f[k] = np.array([r[k] for r in rows], dt)
        for k in ("SubhaloPos", "GroupPos"):
            f[k] = np.array([r[k] for r in rows], np.float32)
        for k in ("SubhaloMass", "GroupMass", "Group_M_Crit200", "Group_M_Mean200"):
            f[k] = np.array([r[k] for r in rows], np.float32)
    return rho, G, S, first


RHO, GRP, SUB, FIRST = make_sim()


HDIV = {"GroupPos", "GroupMass", "Group_M_Crit200", "Group_M_Mean200", "SubhaloPos", "SubhaloMass"}


def merged_view(cols):
    """A column set as lamina reads it back from the merged copy: the stored value/h (in its own dtype) times h."""
    return {k: ((v.astype(np.float64) / H).astype(v.dtype).astype(np.float64) * H if k in HDIV else v)
            for k, v in cols.items()}


def halos_of(kind, mass, merged=False):
    """The halos as lamina should read them: h-free Mpc (wrapped), Msun, particle counts, ids.
    merged: as read from the merged h-free copy (values divided by h there, multiplied back)."""
    to_mpc, to_msun = 1.0 / H / 1000.0, 1e10 / H
    G, S = (merged_view(GRP), merged_view(SUB)) if merged else (GRP, SUB)
    if kind == "groups":
        pos, n = G["GroupPos"], G["GroupLen"]
        m = {"m200c": G["Group_M_Crit200"], "m200m": G["Group_M_Mean200"], "fof": G["GroupMass"]}[mass]
        ids = np.arange(len(n))
        tot = G["GroupMass"]
    else:
        sel = np.arange(len(S["SubhaloLen"]))
        if kind == "centrals":
            sel = sel[FIRST[S["SubhaloGrNr"]] == sel]
        pos, n, ids, tot = S["SubhaloPos"][sel], S["SubhaloLen"][sel], sel, S["SubhaloMass"][sel]
        m = S["SubhaloMass"][sel] if mass == "subhalo" else \
            {"m200c": G["Group_M_Crit200"], "m200m": G["Group_M_Mean200"], "fof": G["GroupMass"]}[mass][S["SubhaloGrNr"][sel]]
    p = pos.astype(np.float64) * to_mpc
    p = np.fmod(p, BOX)
    p[p < 0] += BOX
    p[p >= BOX] = 0.0
    n = n.astype(np.int64)
    mp = float(np.cumsum(tot.astype(np.float64)[n > 0])[-1] / n[n > 0].sum() * to_msun)   # summed in order, as lamina
    return {"pos": p, "mass": m.astype(np.float64) * to_msun, "n": n, "id": ids.astype(np.int64), "mp": mp}


def lamina(*args, sim=SIM, snap=SNAP, check_rc=True):
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")
    full = [str(LAMINA), "void-halos", str(sim / f"snapdir_{snap:03d}"), "--smooth-cells", SMOOTH, *map(str, args)]
    p = subprocess.run(full, capture_output=True, text=True, timeout=900)
    if check_rc:
        assert p.returncode == 0, f"lamina void-halos failed ({p.returncode}): {p.stderr.strip()[-800:]}"
    return p


def read_table(path):
    import h5py
    with h5py.File(path, "r") as f:
        t = {k: f[k][()] for k in f}
        t.update({f"@{k}": (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()})
    return t


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    ok = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
    if not ok:
        bad = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind == "f" else a != b
        i = np.argwhere(bad)[0]
        raise AssertionError(f"{name} differs at {int(bad.sum())} of {a.size} (first {tuple(i)}: {a[tuple(i)]!r} vs "
                             f"{b[tuple(i)]!r})")


def close(name, a, b, rel=1e-11):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: NaN in other places ({int(np.isnan(a).sum())} vs " \
                                                     f"{int(np.isnan(b).sum())})"
    f = np.isfinite(a)
    err = np.max(np.abs(a[f] - b[f]) / np.maximum(np.abs(b[f]), 1e-300)) if f.any() else 0.0
    assert err <= rel, f"{name} differs by {err:.2e} (relative)"


EXACT = ("x_edges", "x_mid", "box_count", "shell_counts", "census_counts", "random_counts", "max_mass_msun",
         "max_mass_x", "max_mass_id", "nearest_massive_x", "halo_void", "halo_x", "halo_x_hmf", "halo_id", "halo_n_particles",
         "halo_mass_msun", "halo_pos_mpc", "shell_matter_cells", "hmf_log10_edges", "hmf_box_count", "hmf_void_count",
         "size_bin", "size_count", "mass_edges")
NEAR = ("nbar_mpc3", "shell_expected", "census_expected", "shell_matter_sum", "stack_halo", "stack_matter",
        "stack_bias", "stack_bias_fit")


def compare(t, r):
    for k in EXACT:
        if k in r:
            same(k, t[k], r[k])
    for k in NEAR:
        close(k, t[k], r[k])
    close("union volume", t["@union_volume_mpc3"], r["union_volume_mpc3"])
    # the legend shares plot_void_halos showed by numpy (empty spheres, nearest massive halo within 2 R)
    cc = t["census_counts"]
    same("census_empty_fraction", t["census_empty_fraction"], (cc == 0).mean(axis=0))
    if "random_counts" in t:
        same("random_empty_fraction", t["random_empty_fraction"], (t["random_counts"] == 0).mean(axis=(0, 1)))
    else:
        assert "random_empty_fraction" not in t
    same("nearest_massive_within2", t["nearest_massive_within2"], (t["nearest_massive_x"] <= 2).mean(axis=0))


def void_sample_ok(t, sample="resolved", radius="r_v", distinct=True, hmf_radius="crossing", hmf_x=0.5):
    """The table's voids are the catalogue's well-resolved (deep) rows with a radius, distinct, inside the wrap cap."""
    import h5py
    with h5py.File(t["@catalogue"], "r") as f:
        v = {k: f["voids"][k][()] for k in f["voids"]}
        cell = float(f.attrs["cell_mpc"])
    idx = t["index"]
    assert len(idx) == int(t["@n_voids"]) > 3, (len(idx), t["@n_voids"])
    assert np.all(v["well_resolved"][idx].astype(bool)), "a void that is not well resolved"
    if sample == "deep":
        assert np.all(v["deep"][idx].astype(bool)), "a void that is not deep"
    r = v["r_v_cells"][idx] * cell if radius == "r_v" else v["r_eff_mpc"][idx].astype(np.float64)
    close("void radii", t["r_mpc"], r, 1e-12 if radius == "r_v" else 1e-7)
    if distinct and radius == "r_v":
        assert np.all(v["distinct"][idx].astype(bool)), "a void that is not distinct"
    # the mass function's radius: the catalogue's of the definition asked, NaN where none or past half the box
    rh = v["r_eff_mpc"][idx].astype(np.float64) if hmf_radius == "r_eff" else \
        v[{"crossing": "r_v_cells", "delta08": "r_v_delta08_cells", "ridge": "r_v_ridge_cells"}[hmf_radius]][idx] * cell
    rh = np.where(np.isfinite(rh) & (rh > 0) & (hmf_x * rh <= 0.5 * BOX), rh, np.nan)
    close("mass function radii", t["r_hmf_mpc"], rh, 1e-12 if hmf_radius != "r_eff" else 1e-7)
    assert t["@hmf_radius"] == hmf_radius and int(t["@n_hmf_radius"]) == int(np.isfinite(rh).sum())
    n = v["coords"].shape[0]
    close("void centres", t["centre_mpc"], (v["coords"][idx] + 0.5) / N * BOX)
    assert n >= len(idx)


def t_default():
    out = TMP / "vh_default.h5"
    lamina("-o", out)
    t = read_table(out)
    assert t["@format"] == "lamina-void-halos-1" and t["@halo_source"] == "catalogue" and t["@halos"] == "groups" \
        and t["@mass"] == "m200c", (t["@format"], t["@halo_source"], t["@halos"], t["@mass"])
    void_sample_ok(t)
    h = halos_of("groups", "m200c")
    close("particle mass", t["@particle_mass_msun"], h["mp"], 1e-12)
    r = ref.reference(t, h, RHO)
    compare(t, r)
    # the mass function within half R_v: fewer halos there than within R_v
    assert int(t["@n_hmf_radius"]) > 3 and t["hmf_void_count"].sum() < (t["halo_x"] < 1).sum(), \
        (int(t["@n_hmf_radius"]), t["hmf_void_count"].sum(), (t["halo_x"] < 1).sum())
    hm = np.asarray(t["halo_mass_msun"], float)            # the mass function leaves out masses below one particle's
    assert ((hm > 0) & (hm < float(t["@particle_mass_msun"]))).sum() == 3 and \
        t["hmf_box_count"].sum() == (hm >= float(t["@particle_mass_msun"])).sum() and t["hmf_log10_edges"][0] > 8, \
        (t["hmf_box_count"].sum(), t["hmf_log10_edges"][:2])
    # the halo cores are emptier than the walls: the stacked ratio rises outward over all voids
    st = t["stack_halo"][-1, -1, :, 0]
    assert np.nanmean(st[:5]) < np.nanmean(st[-10:]), st


def t_sources():
    """groups, centrals and subhalos read alike from the catalogue chunks, the merged catalogue and the trees"""
    for kind, mass in (("groups", "m200c"), ("groups", "fof"), ("centrals", "subhalo"), ("centrals", "m200m"),
                       ("subhalos", "subhalo")):
        tabs = {}
        for tag, sim, src in (("chunks", SIM, "catalogue"), ("merged", SIM2, "catalogue"), ("trees", SIM, "trees")):
            out = TMP / f"vh_{kind}_{mass}_{tag}.h5"
            lamina("-o", out, "--halos", kind, "--mass", mass, "--halo-source", src, "--randoms", "2", "--n-boot", "20",
                   sim=sim)
            tabs[tag] = read_table(out)
        a = tabs["chunks"]
        r = ref.reference(a, halos_of(kind, mass), RHO, randoms=2, n_boot=20)
        compare(a, r)
        # the merged copy's float32 values/h times h can move a halo across a shell edge: its own reference
        compare(tabs["merged"], ref.reference(tabs["merged"], halos_of(kind, mass, merged=True), RHO, randoms=2,
                                              n_boot=20))
        for k in ("halo_id", "halo_n_particles"):
            same(f"{kind}/{mass} merged: {k}", tabs["merged"][k], a[k])
        for tag in ("merged", "trees"):
            b = tabs[tag]
            for k in (("halo_id", "halo_n_particles", "halo_void", "shell_counts", "census_counts", "hmf_box_count")
                      if tag == "trees" else ()):
                same(f"{kind}/{mass} {tag}: {k}", b[k], a[k])
            # the merged file's h-free values times h come back to within a float32 rounding
            close(f"{kind}/{mass} {tag}: halo masses", b["halo_mass_msun"], a["halo_mass_msun"],
                  0 if tag == "trees" else 2e-7)
            close(f"{kind}/{mass} {tag}: positions", b["halo_pos_mpc"], a["halo_pos_mpc"], 0 if tag == "trees" else 2e-7)
        assert tabs["trees"]["@halo_source"] == "trees" and tabs["merged"]["@halo_source"] == "catalogue"
        if kind == "groups":
            assert int(tabs["trees"]["@groups_without_central"]) == 0, tabs["trees"]["@groups_without_central"]


def t_options():
    cases = [
        (["--halos", "centrals", "--mass", "m200c", "--min-particles", "50", "--x-max", "2", "--x-bins", "10",
          "--census", "0.5", "1.5", "--randoms", "3", "--massive", "5e12", "--hmf-x", "0.5", "--hmf-per-dex", "4",
          "--n-boot", "30", "--seed", "7", "--min-count", "2", "--bias-min-delta", "0.2", "--fit-x", "1.5"],
         dict(min_particles=50, x_max=2.0, x_bins=10, census=(0.5, 1.5), randoms=3, massive=(5e12,), hmf_x=0.5,
              hmf_per_dex=4, n_boot=30, seed=7, min_count=2, bias_min_delta=0.2, fit_x=1.5), ("centrals", "m200c"),
         dict(hmf_x=0.5)),
        (["--hmf-radius", "crossing", "--hmf-x", "1.5", "--n-boot", "10", "--randoms", "1"],
         dict(hmf_x=1.5, n_boot=10, randoms=1), ("groups", "m200c"), dict(hmf_radius="crossing", hmf_x=1.5)),
        (["--hmf-radius", "r_eff", "--n-boot", "10", "--randoms", "1"],
         dict(n_boot=10, randoms=1), ("groups", "m200c"), dict(hmf_radius="r_eff")),
        (["--hmf-radius", "ridge", "--n-boot", "10", "--randoms", "1"],
         dict(n_boot=10, randoms=1), ("groups", "m200c"), dict(hmf_radius="ridge")),
        (["--hmf-radius", "delta08", "--hmf-x", "1", "--n-boot", "10", "--randoms", "1"],
         dict(hmf_x=1.0, n_boot=10, randoms=1), ("groups", "m200c"), dict(hmf_radius="delta08", hmf_x=1.0)),
        (["--mass-edges", "3e11", "2e12", "--radius", "r_eff", "--keep-overlaps", "--randoms", "0", "--n-boot", "25",
          "--edges", "0", "3", "6", "20"],
         dict(mass_edges=[3e11, 2e12], randoms=0, n_boot=25, edges=[0, 3, 6, 20]), ("groups", "m200c"),
         dict(radius="r_eff", distinct=False)),
        (["--sample", "deep", "--min-particles", "20", "--n-boot", "10", "--randoms", "1", "--min-count", "1"],
         dict(min_particles=20, n_boot=10, randoms=1, min_count=1), ("groups", "m200c"), dict(sample="deep")),
    ]
    for k, (args, kw, (kind, mass), sample_kw) in enumerate(cases):
        out = TMP / f"vh_opt{k}.h5"
        lamina("-o", out, *args)
        t = read_table(out)
        void_sample_ok(t, **sample_kw)
        r = ref.reference(t, halos_of(kind, mass), RHO, **kw)
        compare(t, r)
        if sample_kw.get("hmf_radius") == "crossing":         # 1.5 crossing radii: halos in the spheres
            assert t["hmf_void_count"].sum() > 0, t["hmf_void_count"]
        if kw.get("randoms", 10) == 0:
            assert "random_counts" not in t


def t_refusals():
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    for args, word in ((["--halos", "subhalos", "--mass", "m200c"], "own mass"),
                       (["--halos", "groups", "--mass", "subhalo"], "groups have no subhalo mass"),
                       (["--halo-source", "fof"], "--halo-source must be auto, catalogue or trees"),
                       (["--census", "1", "0.5"], "--census"),
                       (["--mass-edges", "1e12", "1e11"], "--mass-edges"),
                       (["--x-bins", "0"], "--x-bins"),
                       (["--edges", "5"], "--edges"),
                       (["--hmf-radius", "r_v"], "--hmf-radius")):
        p = lamina("-o", TMP / "x.h5", *args, check_rc=False)
        assert p.returncode == 2 and word in p.stderr, (args, p.returncode, p.stderr)
    # snapshot 67: no catalogue and no tree rows there
    p = lamina("-o", TMP / "x.h5", snap=67, check_rc=False)
    assert p.returncode == 1 and "no subhalos at snapshot 67" in p.stderr, p.stderr
    p = lamina("-o", TMP / "x.h5", "--halo-source", "catalogue", snap=67, check_rc=False)
    assert p.returncode == 1 and "no group catalogue of snapshot 067" in p.stderr, p.stderr
    # grids outside a snapshot's folder: the program's name stands before the message once
    bare = TMP / "bare"
    bare.mkdir(exist_ok=True)
    for f in (SIM / f"snapdir_{SNAP:03d}").glob("ps_output.*"):
        (bare / f.name).symlink_to(f)
    p = subprocess.run([str(LAMINA), "void-halos", str(bare / "ps_output"), "--box-mpc", str(BOX), "-o", str(TMP / "x.h5")],
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 1 and p.stderr == f"lamina void-halos: {bare}/ps_output: no snapshot number (a snapdir_NNN folder of a simulation)\n", \
        (p.returncode, p.stderr)
    assert not (TMP / "x.h5").exists()


def t_script():
    """plot_void_halos.py runs lamina and draws its table: the figures and the kept table"""
    if not LAMINA.is_file():
        raise Skip("lamina is not built")
    out = TMP / "figs"
    env = dict(os.environ, LAMINA_DATA_ROOT=str(DATA), LAMINA_SIM="HALO-Dark", LAMINA_BIN=str(LAMINA))
    p = subprocess.run([sys.executable, str(REPO / "python/plot/plot_void_halos.py"), "--sim", "HALO-Dark", "--snaps",
                        str(SNAP), "67", "--smooth-mpc", SMOOTH, "--out", str(out), "--n-boot", "20", "--randoms", "2"],
                       capture_output=True, text=True, timeout=900, env=env, cwd=str(REPO))
    # 67 has no halos: reported, the run fails as a whole but 50 is drawn
    assert p.returncode == 1 and "snapshot 067" in p.stdout, (p.returncode, p.stdout[-800:], p.stderr[-800:])
    h5 = sorted(out.glob("void_halos_*_z0.50.h5"))
    assert len(h5) == 1, sorted(x.name for x in out.iterdir())
    t = read_table(h5[0])
    assert t["@halos"] == "groups" and int(t["@n_boot"]) == 20
    pngs = sorted(x.name for x in out.glob("void_halos_*_z0.50*.png"))
    assert len(pngs) >= 3, pngs


def t_ratio_bars():
    """The bars of the ratio of the mass functions: the halos in the voids are among those of the box, so a share's (binomial)
    scatter, sqrt(1/nv - 1/nb) of the ratio where there are many; with few, the interval holds the true share in 68% of
    the draws on the average"""
    import plot_void_halos as P
    from scipy.stats import binom
    drawn, line = [], P.style.line
    P.style.line = lambda ax, x, y, err=None, **kw: (drawn.append((np.asarray(y), np.asarray(err))), line(ax, x, y, err=err, **kw))[1]

    def bars(nv, nb):
        """the ratio as a share of its halos, and the ends of its bars"""
        n, tenth = len(nv), 0.1
        P.plot_hmf({"hmf_log10_edges": 10 + 0.2 * np.arange(n + 1), "hmf_box_count": np.array(nb), "hmf_void_count": np.array(nv),
                    "@box_volume_mpc3": 1e5, "@union_volume_mpc3": tenth * 1e5, "@hmf_x": 0.5}, ("test", "$z=0$"), TMP / "hmf.png")
        y, err = drawn[-1]
        down, up = np.broadcast_to(err, (2, n))
        return y * tenth, (y - down) * tenth, (y + up) * tenth
    try:
        p, lo, hi = bars([200, 30, 5000], [1000, 1000, 10000])
        close("the ratio", p, [0.2, 0.03, 0.5], 1e-12)
        close("the bars of many halos", 0.5 * (hi - lo) / p, np.sqrt([1 / 200 - 1 / 1000, 1 / 30 - 1 / 1000, 1 / 5000 - 1 / 10000]), 0.02)
        held = {}
        for n in (10, 30, 100):
            k = np.arange(1, n + 1)
            p, lo, hi = bars(k, [n] * n)
            assert (lo > 0).all() and (hi < 1 + 1e-12).all(), (n, lo, hi)
            shares = np.linspace(0.1, 0.9, 81)
            held[n] = np.mean([binom.pmf(k, n, f)[(lo <= f) & (f <= hi)].sum() for f in shares])
        assert all(abs(v - 0.683) < 0.03 for v in held.values()), held
    finally:
        P.style.line = line
    return ", ".join(f"{n} halos {100 * v:.0f}%" for n, v in held.items())


for name, fn in (("defaults: void sample, shells, matter, stacks, bias, census, randoms, mass function, nearest void", t_default),
                 ("halos alike from catalogue chunks, merged catalogue and trees (groups, centrals, subhalos)", t_sources),
                 ("options: kinds, masses, thresholds, bins, radii, samples, seeds", t_options),
                 ("bad arguments and missing halos refused", t_refusals),
                 ("plot_void_halos.py draws the table", t_script),
                 ("the bars of the share of the halos in the voids: binomial", t_ratio_bars)):
    check(name, fn)
shutil.rmtree(TMP, ignore_errors=True)
raise SystemExit(summary())
