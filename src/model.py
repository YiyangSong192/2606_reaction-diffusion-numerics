"""Gray-Scott reaction-diffusion model and spatial discretization."""

import numpy as np

def initial_condition(n=64, seed=1, radius=None, noise=0.02):
    """Homogeneous state with a central perturbation."""

    rng = np.random.default_rng(seed)
    radius = radius or max(4, n // 10)
    u = np.ones((n, n), dtype=float)
    v = np.zeros((n, n), dtype=float)
    c = n // 2
    sl = slice(c - radius, c + radius)
    u[sl, sl] = 0.50
    v[sl, sl] = 0.25
    u += noise * rng.standard_normal((n, n))
    v += noise * rng.standard_normal((n, n))
    return np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)


def compute_laplacian(z, dx=1.0):
    """Return the five-point Laplacian with periodic boundaries."""

    return (
        np.roll(z, 1, axis=0)
        + np.roll(z, -1, axis=0)
        + np.roll(z, 1, axis=1)
        + np.roll(z, -1, axis=1)
        - 4.0 * z
    ) / (dx * dx)


def reaction(u, v, params):
    uvv = u * v * v
    ru = -uvv + params.F * (1.0 - u)
    rv = uvv - (params.F + params.k) * v
    return ru, rv


def rhs(u, v, params):
    """Evaluate the semi-discrete Gray-Scott right-hand side."""

    ru, rv = reaction(u, v, params)
    du = params.Du * compute_laplacian(u, params.dx) + ru
    dv = params.Dv * compute_laplacian(v, params.dx) + rv
    return du, dv


def diffusion_stability_limit(params):
    """Explicit Euler diffusion limit for a 2D five-point stencil."""

    return params.dx * params.dx / (4.0 * max(params.Du, params.Dv))


def laplacian_eigenvalues(n, dx=1.0):
    """Eigenvalues of the periodic five-point Laplacian on an n by n grid."""

    freq = 2.0 * np.pi * np.fft.fftfreq(n)
    cx = np.cos(freq)[:, None]
    cy = np.cos(freq)[None, :]
    return (2.0 * cx + 2.0 * cy - 4.0) / (dx * dx)
