"""Time integration methods for the semi-discrete Gray-Scott system."""

from time import perf_counter

import numpy as np

from src.config import MAX_ABS_CONCENTRATION, RANDOM_SEED
from src.model import initial_condition, laplacian_eigenvalues, reaction, rhs


METHODS = ("euler", "rk4", "imex")


def step_euler(u, v, dt, params):
    """Advance one Forward Euler step."""

    du, dv = rhs(u, v, params)
    return u + dt * du, v + dt * dv


def step_rk4(u, v, dt, params):
    """Advance one classical fourth-order Runge-Kutta step."""

    k1u, k1v = rhs(u, v, params)
    k2u, k2v = rhs(u + 0.5 * dt * k1u, v + 0.5 * dt * k1v, params)
    k3u, k3v = rhs(u + 0.5 * dt * k2u, v + 0.5 * dt * k2v, params)
    k4u, k4v = rhs(u + dt * k3u, v + dt * k3v, params)
    return (
        u + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u),
        v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
    )


def step_imex(u, v, dt, params, lap_eigs=None):
    """IMEX Euler: explicit reaction, implicit diffusion solved by FFT."""

    lap_eigs = lap_eigs if lap_eigs is not None else laplacian_eigenvalues(u.shape[0], params.dx)
    ru, rv = reaction(u, v, params)
    u_rhs = u + dt * ru
    v_rhs = v + dt * rv
    u_hat = np.fft.fft2(u_rhs) / (1.0 - dt * params.Du * lap_eigs)
    v_hat = np.fft.fft2(v_rhs) / (1.0 - dt * params.Dv * lap_eigs)
    return np.fft.ifft2(u_hat).real, np.fft.ifft2(v_hat).real


def simulate(
    params,
    n=64,
    total_time=500.0,
    dt=1.0,
    method="euler",
    seed=RANDOM_SEED,
    snapshot_count=0,
    stop_threshold=MAX_ABS_CONCENTRATION,
):
    """Run one simulation and return fields, snapshots, and diagnostics."""

    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")

    steps = max(1, int(round(total_time / dt)))
    u, v = initial_condition(n=n, seed=seed)
    lap_eigs = laplacian_eigenvalues(n, params.dx) if method == "imex" else None
    snapshot_every = max(1, steps // max(1, snapshot_count - 1)) if snapshot_count else steps + 1
    snapshots = [(0, u.copy(), v.copy())] if snapshot_count else []
    start = perf_counter()
    unstable = False

    for step in range(1, steps + 1):
        if method == "euler":
            u, v = step_euler(u, v, dt, params)
        elif method == "rk4":
            u, v = step_rk4(u, v, dt, params)
        else:
            u, v = step_imex(u, v, dt, params, lap_eigs=lap_eigs)

        if (
            not np.all(np.isfinite(u))
            or not np.all(np.isfinite(v))
            or max(np.max(np.abs(u)), np.max(np.abs(v))) > stop_threshold
        ):
            unstable = True
            break
        if snapshot_count and (step % snapshot_every == 0 or step == steps):
            snapshots.append((step, u.copy(), v.copy()))

    elapsed = perf_counter() - start
    diagnostics = {
        "method": method,
        "dt": dt,
        "requested_final_time": total_time,
        "actual_final_time": step * dt,
        "steps_requested": steps,
        "steps_completed": step,
        "unstable": unstable,
        "elapsed": elapsed,
        "function_evals": step if method != "rk4" else 4 * step,
        "fft_solves": 2 * step if method == "imex" else 0,
    }
    return u, v, snapshots, diagnostics
