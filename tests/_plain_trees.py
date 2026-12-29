"""SubLink merger trees as their files have them, for the suites that hold lamina's walks against a walk row by row."""
import h5py
import numpy as np


class Trees:
    """The rows of tree files: a column by its name (in the raw units, ckpc/h, of merged files too), the rows of a snapshot."""

    def __init__(self, files):
        parts = {}
        for path in files:
            with h5py.File(path, "r") as f:
                for k, d in f.items():
                    parts.setdefault(k, []).append(d[()] * d.attrs["divided_by_h"] if "divided_by_h" in d.attrs else d[()])
        self.columns = {k: np.concatenate(v) for k, v in parts.items()}
        self.row = {int(n): i for i, n in enumerate(self["SubhaloID"])}

    def __getitem__(self, name):
        return self.columns[name]

    def at(self, snap, subfind=None):
        """The rows of a snapshot, or the row of one of its subhaloes."""
        rows = np.flatnonzero(self["SnapNum"] == snap)
        return rows if subfind is None else rows[self["SubfindID"][rows] == subfind][0]

    def branch(self, row, link="FirstProgenitorID"):
        """The row and those that the link leads to, one after the other: the main progenitors back in time."""
        rows = [row]
        while self[link][rows[-1]] != -1:
            rows.append(self.row[int(self[link][rows[-1]])])
        return np.array(rows)
