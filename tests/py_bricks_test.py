#!/usr/bin/env python3
"""The fast-read copies ('lamina bricks', src/analysis/grids/bricks.h): each grid '<dir>/<prefix>.<suffix>' as 32^3 bricks in
'<dir>/bricks/<prefix>.<suffix>', vouched for by the manifest's "bricks" section while the grid is unchanged.
  * the file is the format bricks.h states, byte for byte (checked here from the grid with numpy, not with lamina's
    reader): bricks in C order, cells in C order inside, a cell's values together, the last brick zero-padded;
  * every plane across x, y and z, slabs and boxes across brick edges read back as the grid's own bytes (float32 and
    float64 grids, 1 to 5 components, n a multiple of 32 or not);
  * the record: up to date on a second run, not vouched for once the grid changes (rewritten by the next run), the
    default grids (the density and the velocity), --all, --suffixes, --force, --keep-free, --keep-free-gb.
Usage:  python3 tests/py_bricks_test.py      (exit 0 = pass; needs ./lamina)"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_bricks_", paths=("python",), mpl_agg=False))
LAMINA = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
B = 32


def lam(*args, ok=True):
    pr = subprocess.run([str(LAMINA), "bricks", *map(str, args)], capture_output=True, text=True, timeout=600)
    if ok:
        assert pr.returncode == 0, (args, pr.stdout[-1500:], pr.stderr[-1500:])
    return pr


def need():
    if not LAMINA.is_file():
        raise Skip(f"{LAMINA} is not built (make lamina)")


def make_output(name, n, dtype, grids):
    """An output '<TMP>/<name>/ps_output' with random grids: {suffix: ncomp}; returns (root, {suffix: array})."""
    d = TMP / name
    d.mkdir(parents=True, exist_ok=True)
    root = d / "ps_output"
    rng = np.random.default_rng(n)
    arrays = {}
    for sfx, nc in grids.items():
        a = rng.standard_normal((n, n, n, nc)).astype(dtype)
        a.tofile(f"{root}.{sfx}")
        arrays[sfx] = a
    return root, arrays


def expected_bricks(a):
    """The format, from the grid alone: (nb^3 bricks in C order) x (B^3 cells in C order) x ncomp, zero-padded."""
    n, nc = a.shape[0], a.shape[3]
    nb = -(-n // B)
    p = np.zeros((nb * B, nb * B, nb * B, nc), a.dtype)
    p[:n, :n, :n] = a
    return p.reshape(nb, B, nb, B, nb, B, nc).transpose(0, 2, 4, 1, 3, 5, 6).tobytes()


def manifest(root):
    return json.loads(Path(f"{root}.manifest.json").read_text())


def read(root, spec):
    out = TMP / "read.bin"
    pr = lam(root, "--read", spec, "--out", out)
    assert pr.stdout.startswith("read "), pr.stdout
    return out.read_bytes()


CASES = (("f32", 40, np.float32, {"a_den": 1, "a_vel": 3, "a_velShear": 5}),
         ("f64", 64, np.float64, {"a_den": 1, "a_vel": 3}))


def t_format():
    need()
    for name, n, dt, grids in CASES:
        root, arrays = make_output(name, n, dt, grids)
        pr = lam(root, "--all")
        assert "fast-read copies" in pr.stdout, pr.stdout
        sec = manifest(root)["bricks"]
        assert sec["format"] == "lamina-bricks-1" and sec["n"] == n and sec["brick"] == B, sec
        assert sec["prefix"] == "ps_output", sec
        for sfx, a in arrays.items():
            rec = sec["files"][sfx]
            st = os.stat(f"{root}.{sfx}")
            assert rec["size"] == st.st_size and rec["mtime_ns"] == st.st_mtime_ns, (sfx, rec)
            assert rec["ncomp"] == a.shape[3] and rec["itemsize"] == a.dtype.itemsize, (sfx, rec)
            got = (root.parent / "bricks" / f"ps_output.{sfx}").read_bytes()
            assert rec["bytes"] == len(got), (sfx, rec, len(got))
            assert got == expected_bricks(a), f"{name} {sfx}: the copy is not the format's bytes"


def t_planes():
    need()
    for name, n, dt, grids in CASES:
        root = TMP / name / "ps_output"
        for sfx, nc in grids.items():
            a = np.fromfile(f"{root}.{sfx}", dtype=dt).reshape(n, n, n, nc)
            for axis, ax in enumerate("xyz"):
                for i in sorted({0, 1, 31, 32, n // 2, n - 1}):
                    if i >= n:
                        continue
                    want = np.take(a, [i], axis=axis).tobytes()
                    assert read(root, f"{sfx}:{ax}:{i}") == want, f"{name} {sfx} {ax}={i}"
            # a slab across a brick edge, and boxes across edges, inside one brick, at the far corner
            assert read(root, f"{sfx}:z:30:35") == a[:, :, 30:35].tobytes(), f"{name} {sfx} z slab"
            assert read(root, f"{sfx}:y:0:{n}") == a.tobytes(), f"{name} {sfx} whole grid"
            for box in ((3, 37, 30, 34, 5, 40), (1, 2, 3, 4, 5, 6), (n - 9, n, n - 1, n, 0, n), (31, 33, 31, 33, 31, 33)):
                x0, x1, y0, y1, z0, z1 = (min(v, n) for v in box)
                spec = ",".join(map(str, (x0, x1, y0, y1, z0, z1)))
                assert read(root, f"{sfx}:{spec}") == a[x0:x1, y0:y1, z0:z1].tobytes(), f"{name} {sfx} box {spec}"
    # a box off the grid is refused
    root = TMP / "f32" / "ps_output"
    pr = lam(root, "--read", "a_den:x:40", "--out", TMP / "x.bin", ok=False)
    assert pr.returncode == 1 and "not within" in pr.stderr, pr.stderr


def t_record():
    need()
    root, arrays = make_output("rec", 33, np.float32, {"a_den": 1, "a_vel": 3, "a_velDivMean": 1, "den": 1})
    pr = lam(root)   # the default grids: the density and the velocity of both passes
    assert "3 fast-read copies" in pr.stdout, pr.stdout
    files = manifest(root)["bricks"]["files"]
    assert sorted(files) == ["a_den", "a_vel", "den"], files
    assert "up to date (3 grids)" in lam(root).stdout
    # a grid that changes: its copy is not vouched for (read refused), the next run writes it again
    a = arrays["a_den"].copy()
    a[0, 0, 0, 0] += 1
    a.tofile(f"{root}.a_den")
    pr = lam(root, "--read", "a_den:z:0", "--out", TMP / "x.bin", ok=False)
    assert pr.returncode == 1 and "changed since its copy was made" in pr.stderr, pr.stderr
    pr = lam(root)
    assert "1 fast-read copies" in pr.stdout and "2 up to date" in pr.stdout, pr.stdout
    assert read(root, "a_den:z:0") == a[:, :, 0].tobytes()
    # --suffixes, --force; a copy of another size than recorded is not vouched for
    pr = lam(root, "--suffixes", "a_velDivMean,den", "--force")
    assert "2 fast-read copies" in pr.stdout, pr.stdout
    assert sorted(manifest(root)["bricks"]["files"]) == ["a_den", "a_vel", "a_velDivMean", "den"]
    cp = root.parent / "bricks" / "ps_output.den"
    cp.write_bytes(cp.read_bytes()[:-4])
    pr = lam(root, "--read", "den:x:0", "--out", TMP / "x.bin", ok=False)
    assert pr.returncode == 1 and "not of its recorded size" in pr.stderr, pr.stderr
    # the record keeps the other sections of the manifest
    m = manifest(root)
    m["coarse"] = {"512": {"files": {}}}
    Path(f"{root}.manifest.json").write_text(json.dumps(m))
    lam(root, "--suffixes", "den")
    m = manifest(root)
    assert "coarse" in m and "den" in m["bricks"]["files"], m
    assert read(root, "den:y:5") == np.fromfile(f"{root}.den", np.float32).reshape(33, 33, 33)[:, 5].tobytes()


def t_keep_free():
    need()
    root, _ = make_output("free", 32, np.float32, {"a_den": 1})
    pr = lam(root, "--keep-free", "100")
    assert "no fast-read copies" in pr.stdout and "makes them anyway" in pr.stdout, pr.stdout
    assert not (root.parent / "bricks" / "ps_output.a_den").exists()
    pr = lam(root, "--keep-free-gb", "1e9")              # (the drivers' rule: a fixed floor, more than any disk holds)
    assert "no fast-read copies" in pr.stdout and " GB of " in pr.stdout, pr.stdout
    assert not (root.parent / "bricks" / "ps_output.a_den").exists()
    assert "1 fast-read copies" in lam(root, "--keep-free", "0", "--keep-free-gb", "0.001").stdout
    # no density: nothing to do; --all with --suffixes refused
    empty = TMP / "empty" / "ps_output"
    empty.parent.mkdir(exist_ok=True)
    assert "no 3D density grid" in lam(empty).stdout
    assert lam(root, "--all", "--suffixes", "a_den", ok=False).returncode == 2


def t_batch():
    """One output that fails (here its bricks folder is a file) is reported; the outputs after it are still copied."""
    need()
    bad, _ = make_output("batch_bad", 32, np.float32, {"a_den": 1})
    good, _ = make_output("batch_good", 32, np.float32, {"a_den": 1})
    (bad.parent / "bricks").write_text("not a folder")
    pr = lam(bad, good, ok=False)
    assert pr.returncode == 1 and str(bad) in pr.stderr and "1 of 2 outputs failed" in pr.stderr, pr.stderr
    assert (good.parent / "bricks" / "ps_output.a_den").is_file() and "1 fast-read copies" in pr.stdout, pr.stdout


check("the copy is the format's bytes (float32 n=40 padded, float64 n=64; 1, 3 and 5 components)", t_format)
check("planes across x, y, z, slabs and boxes across brick edges read back as the grid's bytes", t_planes)
check("the record: up to date, a changed grid rewritten, --suffixes, --force, a damaged copy, other sections kept",
      t_record)
check("--keep-free and --keep-free-gb write nothing (a note); no density: nothing to do", t_keep_free)
check("a batch: one output failing leaves the others copied (exit 1, the failure named)", t_batch)
raise SystemExit(summary())
