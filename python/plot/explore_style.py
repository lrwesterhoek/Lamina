"""The Explore figure's matplotlib style pieces that python/plot/plot_explore_figure.py needs: an ellipse in axes of
unequal scale, a void centre's mark size. The Qt app draws the screen the same way (src/app/explore_save.cc)."""

from __future__ import annotations

import numpy as np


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
