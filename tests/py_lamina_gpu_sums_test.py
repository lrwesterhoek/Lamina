"""The mean-field velocity derivatives' sums on the GPU (src/app/gpu_sums.cc, Qt's RHI compute: Metal on macOS, Direct3D 11 on Windows,
Vulkan elsewhere) against the CPU's (explore_slice.cc gradient_pass): `lamina-app --gpu-check` makes each plane's
mean-field gradient both ways on a made-up velocity grid (n not a multiple of the work groups) and prints how far
apart they are. The GPU sums float32 with compensated running sums, the CPU doubles in a fixed order: they must agree
to 1e-5 of the plane's largest value, for planes normal to each axis at its first, last and an inner index, with the
grid kept on the GPU, sent slab by slab each pass (nothing kept), in many small slabs, and with many planes found in
one pass (more than one dispatch group). SKIP where there is no GPU through Qt's RHI (Linux needs an X server: Xvfb,
and a Vulkan driver, e.g. Mesa's lavapipe).
Usage:  python3 tests/py_lamina_gpu_sums_test.py      (exit 0 = pass; needs ./lamina-app)"""
import json
import os
import sys
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from _harness import REPO, Skip, check, setup, summary

TMP = Path(setup("lamina_gpu_sums_", paths=("tests",), mpl_agg=False))
APP = REPO / "lamina-app"
_XVFB = []


def gpu_env():
    """A window system the GPU can work in: macOS offscreen (Metal), else an X display (Xvfb: Vulkan)."""
    env = {"LC_ALL": "C.UTF-8"}
    if sys.platform in ("darwin", "win32"):     # offscreen: Metal, Direct3D 11
        return dict(env, QT_QPA_PLATFORM="offscreen")
    if os.environ.get("DISPLAY"):
        return dict(env, QT_QPA_PLATFORM="xcb")
    if not shutil.which("Xvfb"):
        return None
    if not _XVFB:
        disp = f":{70 + os.getpid() % 9}"
        _XVFB.append((disp, subprocess.Popen(["Xvfb", disp, "-screen", "0", "640x480x24"],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
        time.sleep(1.0)
    return dict(env, DISPLAY=_XVFB[0][0], QT_QPA_PLATFORM="xcb")


def snapshot(path, box_kpc=35000.0, z=0.5, h=0.6774):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        hd = f.create_group("Header")
        hd.attrs["BoxSize"] = box_kpc
        hd.attrs["Redshift"] = z
        hd.attrs["Time"] = 1.0 / (1.0 + z)
        hd.attrs["HubbleParam"] = h


def output(n):
    """A phase-space run that kept only the velocity (float32 n^3 x 3: waves plus noise) and the density."""
    snap = TMP / f"data{n}" / "TNG50-3-Dark" / "snapdir_099"
    if (snap / "ps_output.a_vel").exists():
        return snap / "ps_output"
    snapshot(snap / "combined_099.hdf5")
    rng = np.random.default_rng(n)
    x = np.indices((n,) * 3).astype(np.float32) * np.float32(2 * np.pi / n)
    v = np.stack([np.sin((c + 1) * x[c] + 0.4 * x[(c + 1) % 3]) * (100 + 30 * c) for c in range(3)], axis=-1)
    v = (v + 20 * rng.standard_normal(v.shape)).astype(np.float32)
    (snap / "ps_output.a_vel").write_bytes(v.tobytes())
    (snap / "ps_output.a_den").write_bytes((1 + rng.random((n,) * 3)).astype(np.float32).tobytes())
    return snap / "ps_output"


def gpu_check(spec, env=None):
    if not APP.exists():
        raise Skip("./lamina-app is not built (make lamina-app)")
    base = gpu_env()
    if base is None:
        raise Skip("no X server (Xvfb) for the GPU here")
    f = TMP / "spec.json"
    f.write_text(json.dumps(spec))
    e = {**os.environ, "LAMINA_REPO": str(REPO), **base, **(env or {})}
    p = subprocess.run([str(APP), "--gpu-check", str(f)], capture_output=True, text=True, timeout=900, env=e)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    if not out["gpu"] or "CPU makes" in out["backend"]:
        raise Skip(out["backend"])
    return out


def agree(out, rows):
    assert len(out["planes"]) == rows, out
    for r in out["planes"]:
        assert r["max_rel"] < 1e-5, r


def t_kept():
    n = 67
    planes = [[a, i] for a in range(3) for i in (0, 31, n - 1)]
    out = gpu_check({"output": str(output(n)), "planes": planes})
    print("   ", out["backend"])
    agree(out, len(planes))


def t_streamed():
    n = 67
    planes = [[a, 40] for a in range(3)]
    agree(gpu_check({"output": str(output(n)), "planes": planes, "kept_gb": 0}), 3)


def t_small_slabs():
    n = 67
    planes = [[a, i] for a in range(3) for i in (0, 5, n - 1)]
    layer = n * n * 3 * 4
    for kept in (None, 0):
        spec = {"output": str(output(n)), "planes": planes}
        if kept is not None:
            spec["kept_gb"] = kept
        agree(gpu_check(spec, {"LAMINA_GPU_SLAB_BYTES": str(3 * layer)}), len(planes))


def t_together():
    n = 48
    for axis in range(3):
        out = gpu_check({"output": str(output(n)), "planes": [],
                         "together": {"axis": axis, "indices": list(range(0, n, 2))}},
                        {"LAMINA_GPU_SLAB_BYTES": str(5 * n * n * 3 * 4)})
        agree(out, 1)
        assert out["planes"][0]["together"] == n // 2, out


for t in (t_kept, t_streamed, t_small_slabs, t_together):
    check(t.__name__, t)
for _, p in _XVFB:
    p.terminate()
summary()
