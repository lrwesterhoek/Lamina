"""The Explore figure's matplotlib style pieces that python/plot/plot_explore_figure.py needs: the cosmic-web class
colours and colour bar, an ellipse in axes of unequal scale, a void centre's mark size. The Qt app draws the screen the
same way (src/analysis/explore_view.cc web classes, src/app/explore_save.cc)."""

from __future__ import annotations

import numpy as np

# the cosmic-web class maps: a cell's class is the number of eigenvalues above the threshold (src/web_fields.cc:
# 0 void, 1 wall, 2 filament, 3 node; in 2D 0 void, 1 filament, 2 node), drawn in four fixed colours with the classes'
# names on the colour bar, never as a continuous scale
WEB_CMAP = "web classes"
WEB_COLOURS = ("#26456e", "#6fa8c9", "#f0a830", "#c3262d")


def web_classes(dim: int = 3) -> tuple[str, ...]:
    """The class names of a T-web / V-web map, by value (0, 1, ...)."""
    return ("void", "filament", "node") if dim == 2 else ("void", "wall", "filament", "node")


def mpl_cmap(cmap: str):
    """A colour map name as matplotlib takes it: the web classes' listed colours, any other name as it is."""
    if cmap == WEB_CMAP:
        from matplotlib.colors import ListedColormap
        return ListedColormap(WEB_COLOURS, name=WEB_CMAP)
    return cmap


def class_colorbar_mpl(cb, dim: int = 3) -> None:
    """A saved figure's colour bar of a web-class map: a tick at each class value, labelled with its name."""
    names = web_classes(dim)
    cb.set_ticks(list(range(len(names))))
    cb.set_ticklabels(list(names))
    cb.ax.tick_params(length=0)


def scale_ellipse(rx: float, ry: float, angle: float, k0: float, k1: float) -> tuple[float, float, float]:
    """An ellipse (semi-axes rx >= ry, its rx axis at 'angle' degrees, matplotlib's sense) in axes scaled by k0 along
    x and k1 along y (a saved figure's unit: Mpc/h, cells): (rx', ry', angle') of the same curve."""
    if abs(k0 - k1) <= 1e-12 * max(abs(k0), abs(k1), 1e-300):
        return rx * k0, ry * k0, angle
    t = np.radians(angle)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    D = np.diag([k0, k1])
    w, U = np.linalg.eigh(D @ R @ np.diag([rx * rx, ry * ry]) @ R.T @ D)
    angle = float(np.degrees(np.arctan2(U[1, 1], U[0, 1])))
    return float(np.sqrt(max(w[1], 0.0))), float(np.sqrt(max(w[0], 0.0))), angle


MARK_PT = 3.2                   # a void centre's mark in a saved figure (points across; the screen's is 5 pixels)
