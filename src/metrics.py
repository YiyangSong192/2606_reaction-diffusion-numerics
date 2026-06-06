"""Metrics for accuracy, stability, and pattern preservation."""

import numpy as np


def rmse(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return np.inf
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2)))


def gradient_energy(z, dx=1.0):
    gx = (np.roll(z, -1, axis=0) - np.roll(z, 1, axis=0)) / (2.0 * dx)
    gy = (np.roll(z, -1, axis=1) - np.roll(z, 1, axis=1)) / (2.0 * dx)
    return float(np.mean(gx * gx + gy * gy))


def active_area_ratio(z, threshold=0.1):
    return float(np.mean(z > threshold))


def concentration_summary(u, v, dx=1.0):
    return {
        "u_min": float(np.nanmin(u)),
        "u_max": float(np.nanmax(u)),
        "v_min": float(np.nanmin(v)),
        "v_max": float(np.nanmax(v)),
        "v_mean": float(np.nanmean(v)),
        "v_std": float(np.nanstd(v)),
        "v_active_ratio": active_area_ratio(v),
        "v_gradient_energy": gradient_energy(v, dx=dx),
    }


def is_unphysical(u, v, lower=-0.2, upper=2.0):
    if not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
        return True
    return bool(np.nanmin(u) < lower or np.nanmin(v) < lower or np.nanmax(u) > upper or np.nanmax(v) > upper)
