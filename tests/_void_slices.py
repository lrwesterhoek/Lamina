"""The voids of an output as 'lamina voids' finds them and the outlines of a slice as 'lamina explore voids' draws them (held
against stored answers by py_lamina_explore_voids_test.py), for the suites of the app, which must show the same."""
import json
import subprocess
from pathlib import Path

import numpy as np


class Voids:
    def __init__(self, lamina, root, sigma, cache):
        self.lamina, self.root, self.sigma = str(lamina), str(root), float(sigma)
        p = subprocess.run([self.lamina, "voids", f"{root}.a_den", "--json", "--smooth-mpc", repr(sigma), "--cache-dir", str(cache)],
                           capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr[-800:]
        self.path = Path(cache).parent / f"voids of {Path(root).parent.name}.json"
        self.path.write_text(p.stdout)
        self.table = self.path.with_name(f"tree of {Path(root).parent.name}.{sigma:g}.hdf5")
        res = json.loads(p.stdout.strip().splitlines()[-1])
        numbers = lambda v: np.array([np.nan if x is None else x for x in v], float)                           # noqa: E731
        self.centres = np.reshape(res["centres_mpc"], (-1, 3))
        self.r_v, self.r_eff, self.delta = (numbers(res[k]) for k in ("r_v_mpc", "r_eff_mpc", "delta"))
        drawn = self.ask([])
        self.r_ell, self.semi = numbers(drawn["r"]), np.array([numbers(s) for s in drawn["semi"]])
        self.fit, self.radius = self.r_ell, None

    def ask(self, slices, **more):
        p = subprocess.run([self.lamina, "explore", "voids"], input=json.dumps([{"catalogue": str(self.path), "slices": slices, **more}]),
                           capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr[-800:]
        return json.loads(p.stdout)[0]

    def own(self, planes=()):
        """The voids' own shapes, from a table of 'lamina void-tree' (its numbers are held against numpy by py_lamina_void_shapes_test.py):
        their radii, and of each of these planes {"areas": {void: Mpc^2}, "in": the void at each of its n x n pixels, [y down, x]}.
        From here on 'outlines' has each ellipsoid at its void's own volume, as the app draws it."""
        if not self.table.exists():
            p = subprocess.run([self.lamina, "void-tree", f"{self.root}.a_den", "-o", str(self.table), "--smooth-mpc", repr(self.sigma), "--cells", "256"],
                               capture_output=True, text=True, timeout=300)
            assert p.returncode == 0, p.stderr[-800:]
        a = self.ask([], table=str(self.table), planes=list(planes))
        self.radius = np.array([np.nan if x is None else x for x in a["radius"]], float)
        self.semi, self.r_ell = self.semi * (self.radius / self.r_ell)[:, None], self.radius
        out = []
        for q, p in zip(planes, a["planes"]):
            areas = {}
            for k, _x, _y, area in p["pieces"]:
                areas[k] = areas.get(k, 0) + area
            out.append({"areas": areas, "in": np.array(p["in"], float).astype(int).reshape(q["n"], q["n"])})
        return out

    def outlines(self, axis, position, side, half, lo=(0.0, 0.0), hi=(50.0, 50.0), depth=0.0):
        """(the voids drawn, {ellipses, marks}) of a slice in a picture of 'side' pixels a side."""
        s = self.ask([{"axis": axis, "position": position, "lo": list(lo), "hi": list(hi), "n0": side, "n1": side, "half": half}],
                     **({} if self.radius is None else {"times": np.nan_to_num(self.radius / self.fit, nan=1).tolist()}))["slices"][0]
        there = lambda row: self.radius is None or np.isfinite(self.radius[row])                               # noqa: E731
        deep = lambda row: there(row) and (depth == 0 or self.delta[row] <= depth)                             # noqa: E731
        return [k for k in s["rows"] if deep(k)], {kind: [o for o in s[kind] if deep(o[row])] for kind, row in (("ellipses", -1), ("marks", 2))}
