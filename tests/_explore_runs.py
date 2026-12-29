"""The runs of an Explore suite as numpy reads them: what `lamina explore outputs` says of each (held against stored answers by
py_lamina_explore_data_test.py), and its grids straight from their files."""
import json
import subprocess
from types import SimpleNamespace

import numpy as np

XYZ = ("x", "y", "z")


class Run(SimpleNamespace):
    """One entry of `lamina explore outputs`: root, dim, n, dtype, files {name: [path, components, averaged]}, lo, length, ..."""

    def grid(self, name):
        """A stored field: (n, n, n), of a vector or tensor (n, n, n, components); 2D runs one side fewer."""
        path, ncomp, _averaged = self.files[name]
        return np.memmap(path, self.dtype, "r", shape=(self.n,) * self.dim + ((ncomp,) if ncomp > 1 else ()))

    def plane(self, name, axis, index, component="value"):
        """A 3D run's map as the grid's file has it: a scalar, or a vector's component or length, in the map's units."""
        a = np.take(self.grid(name), index, axis).astype(float)
        if name == "vorticity":                     # (stored as W_xy, W_xz, W_yz, half of -w_z, w_y, -w_x)
            a = 2 * np.stack([-a[..., 2], a[..., 1], -a[..., 0]], -1)
        if a.ndim == 3:
            a = a[..., XYZ.index(component)] if component in XYZ else np.sqrt((a * a).sum(axis=-1))
        return a * self.factor(name)

    def factor(self, name):
        """What turns the stored numbers into the map's: a snapshot's velocities into peculiar km/s."""
        return self.per_field[name]["factor"]


def runs(lamina, root, dirs=()):
    """{root: Run} of the outputs under a data root and in folders beside it."""
    p = subprocess.run([str(lamina), "explore", "outputs", "--root", str(root), *(a for d in dirs for a in ("--dir", str(d)))],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    return {o["root"]: Run(**o) for o in json.loads(p.stdout)}
