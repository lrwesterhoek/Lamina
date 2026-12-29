"""The voids of an output as 'lamina voids' finds them and the outlines of a slice as 'lamina explore voids' draws them (held
against stored answers by py_lamina_explore_voids_test.py), for the suites of the app, which must show the same."""
import json
import subprocess
from pathlib import Path

import numpy as np


class Voids:
    def __init__(self, lamina, root, sigma, cache):
        self.lamina = str(lamina)
        p = subprocess.run([self.lamina, "voids", f"{root}.a_den", "--json", "--smooth-mpc", repr(sigma), "--cache-dir", str(cache)],
                           capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr[-800:]
        self.path = Path(cache).parent / f"voids of {Path(root).parent.name}.json"
        self.path.write_text(p.stdout)
        res = json.loads(p.stdout.strip().splitlines()[-1])
        numbers = lambda v: np.array([np.nan if x is None else x for x in v], float)                           # noqa: E731
        self.centres = np.reshape(res["centres_mpc"], (-1, 3))
        self.r_v, self.r_eff, self.delta = (numbers(res[k]) for k in ("r_v_mpc", "r_eff_mpc", "delta"))
        drawn = self.ask([])
        self.r_ell, self.semi = numbers(drawn["r"]), np.array([numbers(s) for s in drawn["semi"]])

    def ask(self, slices):
        p = subprocess.run([self.lamina, "explore", "voids"], input=json.dumps([{"catalogue": str(self.path), "slices": slices}]),
                           capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr[-800:]
        return json.loads(p.stdout)[0]

    def outlines(self, axis, position, side, half, lo=(0.0, 0.0), hi=(50.0, 50.0), shape="ellipsoid", dashed=False, depth=0.0):
        """(the voids drawn, {circles, dashed, ellipses, marks}) of a slice in a picture of 'side' pixels a side."""
        s = self.ask([{"axis": axis, "position": position, "lo": list(lo), "hi": list(hi), "n0": side, "n1": side, "half": half,
                       "shape": shape, "dashed": dashed}])["slices"][0]
        deep = lambda row: depth == 0 or self.delta[row] <= depth                                              # noqa: E731
        row = {"marks": 2}
        return [k for k in s["rows"] if deep(k)], {kind: [o for o in some if deep(o[row.get(kind, -1)])] for kind, some in s["overlay"].items()}
