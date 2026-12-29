"""The numbers plot_velDiv_den computed in Python before 'lamina veldiv' (the reference its test compares with):
process_fields, compute_regression and sample_scatter_data as the script had them; RNG is the scatter sample's
generator (the script's module-level default_rng(CORRELATION_SEED)), set by the caller."""

import numpy as np

from dtfelib import gridtools as dtfe

RNG = np.random.default_rng(42)


def process_fields(density_field, velDiv_field, sigma=0):
    # u-units -> peculiar km/s is applied centrally by FieldSet.load()
    # (dtfelib.io._VELOCITY_SCALE_EXP) -- no sqrt(a) correction here.
    mean_density = np.mean(density_field)
    delta_field = (density_field - mean_density) / mean_density
    delta_field = dtfe.smooth_field(delta_field, sigma=sigma)
    velDiv_field = dtfe.smooth_field(velDiv_field, sigma=sigma)
    return delta_field, velDiv_field

def compute_regression(delta_field, velDiv_field, threshold=1e-3, delta_range=None):
    delta_flat = delta_field.flatten()
    velDiv_flat = velDiv_field.flatten()
    
    mask = np.abs(delta_flat) > threshold
    
    if delta_range is not None:
        delta_min, delta_max = delta_range
        range_mask = (delta_flat >= delta_min) & (delta_flat <= delta_max)
        mask = mask & range_mask
    
    delta_reg = delta_flat[mask]
    velDiv_reg = velDiv_flat[mask]
    
    slope_reg = np.sum(delta_reg * velDiv_reg) / np.sum(delta_reg**2)
    return slope_reg, delta_reg, velDiv_reg

def sample_scatter_data(delta_reg, velDiv_reg, sample_size=100000, delta_range=None):
    if delta_range is not None:
        delta_min, delta_max = delta_range
        mask = (delta_reg >= delta_min) & (delta_reg <= delta_max)
        delta_reg = delta_reg[mask]
        velDiv_reg = velDiv_reg[mask]
    
    n_points = delta_reg.size
    if n_points > sample_size:
        idx = RNG.choice(n_points, size=sample_size, replace=False)
        return delta_reg[idx], velDiv_reg[idx]

    return delta_reg, velDiv_reg
