"""Reproducible experiments used in the course report."""

import os
import platform
import sys

import numpy as np

from src.config import (
    DT_SCAN,
    MAX_ABS_CONCENTRATION,
    PARAMS,
    PATTERN_GRID_SIZE,
    RANDOM_SEED,
    REFERENCE_DT,
    SCAN_FINAL_TIME,
    SCAN_GRID_SIZE,
)
from src.io_utils import FIGURES, TABLES, ensure_dirs, write_csv
from src.metrics import concentration_summary, is_unphysical, rmse
from src.model import diffusion_stability_limit, initial_condition, laplacian_eigenvalues
from src.plotting import (
    plot_accuracy,
    plot_best_method_by_tolerance,
    plot_dt_max,
    plot_efficiency,
    plot_grid_sensitivity,
    plot_loglog_accuracy,
    plot_mean_concentrations,
    plot_pattern_comparison,
    plot_reference_convergence,
    plot_runtime_vs_dt,
    plot_snapshots,
    plot_stability,
    plot_unstable_example,
)
from src.solvers import simulate, step_euler, step_imex, step_rk4


METHODS = ("euler", "rk4", "imex")


def _result_row(u, v, diagnostics, include_error=None):
    """Build one table row using the shared stability classification."""

    row = {
        **diagnostics,
        **concentration_summary(u, v, dx=PARAMS.dx),
        "unstable": bool(diagnostics["unstable"] or is_unphysical(u, v)),
    }
    if include_error is not None:
        ref_u, ref_v = include_error
        row["rmse_u"] = rmse(u, ref_u)
        row["rmse_v"] = rmse(v, ref_v)
    return row


def run_baseline():
    """Generate snapshots showing the formation of a Gray-Scott pattern."""

    u, v, snapshots, diagnostics = simulate(
        PARAMS,
        n=PATTERN_GRID_SIZE,
        total_time=2500.0,
        dt=1.0,
        method="imex",
        seed=RANDOM_SEED,
        snapshot_count=6,
    )
    plot_snapshots(snapshots, FIGURES / "baseline_snapshots.png")
    return _result_row(u, v, diagnostics)


def compute_reference(dt=REFERENCE_DT, n=SCAN_GRID_SIZE, total_time=SCAN_FINAL_TIME):
    """Compute the small-step RK4 numerical reference used by error experiments."""

    ref_u, ref_v, _snapshots, diagnostics = simulate(
        PARAMS, n=n, total_time=total_time, dt=dt, method="rk4", seed=RANDOM_SEED
    )
    if diagnostics["unstable"]:
        raise RuntimeError("The RK4 numerical reference became unstable.")
    return ref_u, ref_v


def run_accuracy_experiment():
    """Compare final-field errors for representative stable time steps."""

    reference = compute_reference()
    rows = []
    for method in METHODS:
        for dt in (0.25, 0.5, 1.0, 1.5, 2.0):
            u, v, _snapshots, diagnostics = simulate(
                PARAMS,
                n=SCAN_GRID_SIZE,
                total_time=SCAN_FINAL_TIME,
                dt=dt,
                method=method,
                seed=RANDOM_SEED,
            )
            rows.append(_result_row(u, v, diagnostics, include_error=reference))
    write_csv(rows, TABLES / "accuracy_vs_dt.csv")
    plot_accuracy(rows, FIGURES / "accuracy_vs_dt.png")
    plot_efficiency(rows, FIGURES / "efficiency_tradeoff.png")
    return rows


def run_runtime_comparison():
    """Measure runtimes under the same model, grid, and final time."""

    rows = []
    for method in METHODS:
        for dt in (0.25, 0.5, 1.0, 1.5, 2.0):
            u, v, _snapshots, diagnostics = simulate(
                PARAMS,
                n=SCAN_GRID_SIZE,
                total_time=SCAN_FINAL_TIME,
                dt=dt,
                method=method,
                seed=RANDOM_SEED,
            )
            rows.append(_result_row(u, v, diagnostics))
    write_csv(rows, TABLES / "runtime_compare.csv")
    plot_runtime_vs_dt(rows, FIGURES / "runtime_vs_dt.png")
    return rows


def run_stability_scan():
    """Classify stable and failed runs over a practical time-step scan."""

    rows = []
    explicit_limit = diffusion_stability_limit(PARAMS)
    for method in METHODS:
        for dt in DT_SCAN:
            u, v, _snapshots, diagnostics = simulate(
                PARAMS,
                n=SCAN_GRID_SIZE,
                total_time=SCAN_FINAL_TIME,
                dt=dt,
                method=method,
                seed=RANDOM_SEED,
            )
            row = _result_row(u, v, diagnostics)
            row["explicit_diffusion_limit"] = explicit_limit
            rows.append(row)
    write_csv(rows, TABLES / "stability_scan.csv")
    plot_stability(rows, FIGURES / "stability_heatmap.png")
    return rows


def summarize_stable_steps(stability_rows):
    """Extract the largest stable scanned dt for each method."""

    rows = []
    explicit_limit = diffusion_stability_limit(PARAMS)
    euler_max = None
    for method in METHODS:
        stable_dts = [r["dt"] for r in stability_rows if r["method"] == method and not r["unstable"]]
        dt_max = max(stable_dts) if stable_dts else 0.0
        if method == "euler":
            euler_max = dt_max
        rows.append(
            {
                "method": method,
                "dt_max_stable": dt_max,
                "explicit_diffusion_limit": explicit_limit,
                "relative_to_euler": dt_max / euler_max if euler_max else 1.0,
            }
        )
    write_csv(rows, TABLES / "dt_max_summary.csv")
    write_csv(stability_rows, TABLES / "dt_max_trials.csv")
    plot_dt_max(rows, FIGURES / "dt_max_comparison.png")
    return rows


def run_pattern_comparison():
    """Compare representative final patterns in a horizontal figure."""

    rows = []
    patterns = []
    cases = (("euler", 1.0), ("euler", 2.0), ("rk4", 2.0), ("imex", 2.0), ("imex", 8.0))
    for method, dt in cases:
        u, v, _snapshots, diagnostics = simulate(
            PARAMS,
            n=PATTERN_GRID_SIZE,
            total_time=800.0,
            dt=dt,
            method=method,
            seed=RANDOM_SEED,
        )
        row = _result_row(u, v, diagnostics)
        rows.append(row)
        patterns.append((f"{method.upper()}\ndt={dt}\nfailed={row['unstable']}", v))
    write_csv(rows, TABLES / "pattern_metrics.csv")
    plot_pattern_comparison(patterns, FIGURES / "pattern_comparison.png")
    return rows


def run_unstable_example():
    """Show a stable Euler run beside a failed large-step run."""

    cases = []
    fields = []
    for label, dt in (("stable_euler_dt_1", 1.0), ("unstable_euler_dt_2", 2.0)):
        u, v, _snapshots, diagnostics = simulate(
            PARAMS,
            n=PATTERN_GRID_SIZE,
            total_time=SCAN_FINAL_TIME,
            dt=dt,
            method="euler",
            seed=RANDOM_SEED,
        )
        row = {"case": label, **_result_row(u, v, diagnostics)}
        cases.append(row)
        fields.append(v)
    write_csv(cases, TABLES / "unstable_example.csv")
    plot_unstable_example(
        fields[0],
        fields[1],
        FIGURES / "unstable_example.png",
        stable_label="Euler dt=1.0, stable",
        unstable_label="Euler dt=2.0, failed",
    )
    return cases


def run_tolerance_selection():
    """Choose the fastest stable candidate under each RMSE tolerance."""

    reference = compute_reference()
    candidates = []
    for method in METHODS:
        for dt in (0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0):
            u, v, _snapshots, diagnostics = simulate(
                PARAMS,
                n=SCAN_GRID_SIZE,
                total_time=SCAN_FINAL_TIME,
                dt=dt,
                method=method,
                seed=RANDOM_SEED,
            )
            candidates.append(_result_row(u, v, diagnostics, include_error=reference))

    best_rows = []
    for tolerance in (1e-2, 5e-3, 1e-3):
        feasible = [r for r in candidates if not r["unstable"] and r["rmse_v"] <= tolerance]
        if not feasible:
            best_rows.append(
                {
                    "tolerance": tolerance,
                    "best_method": "none",
                    "dt": "",
                    "rmse_v": "",
                    "elapsed": "",
                    "steps_completed": "",
                    "note": "No stable candidate met this tolerance.",
                }
            )
            continue
        best = min(feasible, key=lambda row: row["elapsed"])
        best_rows.append(
            {
                "tolerance": tolerance,
                "best_method": best["method"],
                "dt": best["dt"],
                "rmse_v": best["rmse_v"],
                "elapsed": best["elapsed"],
                "steps_completed": best["steps_completed"],
                "note": "Fastest stable candidate in the tested set.",
            }
        )
    write_csv(candidates, TABLES / "optimization_candidates.csv")
    write_csv(best_rows, TABLES / "best_method_by_tolerance.csv")
    plot_best_method_by_tolerance(best_rows, FIGURES / "best_method_by_tolerance.png")
    return best_rows


def run_reference_convergence():
    """Compare the report reference step with a step half as large."""

    coarse_dt = REFERENCE_DT
    fine_dt = REFERENCE_DT / 2.0
    coarse_u, coarse_v = compute_reference(dt=coarse_dt)
    fine_u, fine_v = compute_reference(dt=fine_dt)
    difference = fine_v - coarse_v
    rows = [
        {
            "grid_size": f"{SCAN_GRID_SIZE}x{SCAN_GRID_SIZE}",
            "T": SCAN_FINAL_TIME,
            "dt_ref_coarse": coarse_dt,
            "dt_ref_fine": fine_dt,
            "RMSE_between_refs": rmse(fine_v, coarse_v),
            "max_abs_diff": float(np.max(np.abs(difference))),
            "note": "Numerical sensitivity check; not an analytic truth test.",
        }
    ]
    write_csv(rows, TABLES / "reference_convergence.csv")
    plot_reference_convergence(
        coarse_v, fine_v, FIGURES / "reference_convergence.png", coarse_dt=coarse_dt, fine_dt=fine_dt
    )
    return rows


def run_loglog_analysis(accuracy_rows):
    """Estimate empirical error slopes using stable positive-error points."""

    slope_rows = []
    plot_series = []
    for method in METHODS:
        subset = sorted(
            (
                (float(row["dt"]), float(row["rmse_v"]))
                for row in accuracy_rows
                if row["method"] == method and not row["unstable"] and row["rmse_v"] > 0
            ),
            key=lambda item: item[0],
        )
        dts = np.array([item[0] for item in subset])
        errors = np.array([item[1] for item in subset])
        fitted_errors = None
        if len(subset) >= 3:
            slope, intercept = np.polyfit(np.log(dts), np.log(errors), 1)
            fitted_errors = np.exp(intercept + slope * np.log(dts))
            note = "Empirical stable-point fit; affected by spatial, reference, nonlinear, and stability errors."
            fitted_slope = float(slope)
        else:
            note = "Fewer than three usable points; no reliable fit."
            fitted_slope = ""
        slope_rows.append(
            {
                "method": method,
                "fitted_slope": fitted_slope,
                "used_dt_values": ";".join(str(value) for value in dts),
                "num_points": len(subset),
                "note": note,
            }
        )
        plot_series.append((method, dts, errors, fitted_errors))
    write_csv(slope_rows, TABLES / "loglog_error_slopes.csv")
    plot_loglog_accuracy(plot_series, FIGURES / "accuracy_vs_dt_loglog.png")
    return slope_rows


def write_stability_criteria():
    """Record the exact numerical failure criteria used by the code."""

    rows = [
        {
            "criterion": "NaN or Inf in u or v",
            "threshold_or_condition": "not all values are finite",
            "code_location": "src/solvers.py: simulate",
            "note": "Core early-stop criterion.",
        },
        {
            "criterion": "Absolute concentration too large",
            "threshold_or_condition": f"max(abs(u), abs(v)) > {MAX_ABS_CONCENTRATION}",
            "code_location": "src/config.py and src/solvers.py",
            "note": "Core early-stop criterion.",
        },
        {
            "criterion": "Clearly unphysical final concentration",
            "threshold_or_condition": "u or v below -0.2, or above 2.0",
            "code_location": "src/metrics.py: is_unphysical",
            "note": "Post-run classification used by experiments.",
        },
        {
            "criterion": "Calculation ended early",
            "threshold_or_condition": "steps_completed < steps_requested",
            "code_location": "src/solvers.py diagnostics",
            "note": "Prevents a failed short run from being treated as efficient.",
        },
    ]
    write_csv(rows, TABLES / "stability_criteria.csv")
    return rows


def _advance(method, u, v, dt, lap_eigs):
    if method == "euler":
        return step_euler(u, v, dt, PARAMS)
    if method == "rk4":
        return step_rk4(u, v, dt, PARAMS)
    return step_imex(u, v, dt, PARAMS, lap_eigs=lap_eigs)


def run_mean_concentration_diagnostics():
    """Track mean concentrations to support, not prove, failure diagnosis."""

    rows = []
    plot_series = []
    for method, dt in (("euler", 1.0), ("euler", 2.0), ("rk4", 2.0), ("imex", 8.0)):
        steps = max(1, int(round(SCAN_FINAL_TIME / dt)))
        sample_every = max(1, steps // 100)
        u, v = initial_condition(n=SCAN_GRID_SIZE, seed=RANDOM_SEED)
        lap_eigs = laplacian_eigenvalues(SCAN_GRID_SIZE, PARAMS.dx) if method == "imex" else None
        series = {"method": method, "dt": dt, "times": [], "mean_u": [], "mean_v": [], "failed": False}

        def record(step, status):
            rows.append(
                {
                    "method": method,
                    "dt": dt,
                    "time": step * dt,
                    "mean_u": float(np.nanmean(u)),
                    "mean_v": float(np.nanmean(v)),
                    "max_abs_u": float(np.nanmax(np.abs(u))),
                    "max_abs_v": float(np.nanmax(np.abs(v))),
                    "stable_or_failed": status,
                }
            )
            series["times"].append(step * dt)
            series["mean_u"].append(float(np.nanmean(u)))
            series["mean_v"].append(float(np.nanmean(v)))

        record(0, "running")
        for step in range(1, steps + 1):
            u, v = _advance(method, u, v, dt, lap_eigs)
            failed = (
                not np.all(np.isfinite(u))
                or not np.all(np.isfinite(v))
                or max(np.nanmax(np.abs(u)), np.nanmax(np.abs(v))) > MAX_ABS_CONCENTRATION
            )
            if step % sample_every == 0 or step == steps or failed:
                record(step, "failed" if failed else "stable")
            if failed:
                series["failed"] = True
                break
        plot_series.append(series)

    write_csv(rows, TABLES / "mean_concentration_diagnostics.csv")
    plot_mean_concentrations(plot_series, FIGURES / "mean_concentration_diagnostics.png")
    return rows


def run_grid_size_sensitivity():
    """Compare two grid sizes with dx fixed; this is not grid refinement."""

    rows = []
    for n in (64, 128):
        reference = compute_reference(dt=0.25, n=n, total_time=200.0)
        for method in METHODS:
            u, v, _snapshots, diagnostics = simulate(
                PARAMS, n=n, total_time=200.0, dt=1.0, method=method, seed=RANDOM_SEED
            )
            row = _result_row(u, v, diagnostics, include_error=reference)
            rows.append(
                {
                    "grid_size": f"{n}x{n}",
                    "dx": PARAMS.dx,
                    "T": 200.0,
                    "method": method,
                    "dt": 1.0,
                    "reference_method": "rk4",
                    "reference_dt": 0.25,
                    "unstable": row["unstable"],
                    "rmse_v": row["rmse_v"],
                    "elapsed": row["elapsed"],
                    "note": "Grid-size sensitivity with dx fixed; not a grid-refinement convergence test.",
                }
            )
    write_csv(rows, TABLES / "grid_sensitivity.csv")
    plot_grid_sensitivity(rows, FIGURES / "grid_sensitivity.png")
    return rows


def write_runtime_environment():
    """Record the environment for interpreting relative runtime measurements."""

    rows = [
        {
            "Python version": sys.version.replace("\n", " "),
            "NumPy version": np.__version__,
            "CPU information": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
            "OS information": platform.platform(),
            "whether GPU is used": "No",
            "note": "NumPy CPU arrays only; runtimes are relative comparisons on this machine.",
        }
    ]
    write_csv(rows, TABLES / "runtime_environment.csv")
    return rows


def validate_outputs():
    """Check that every report-facing artifact exists and is nonempty."""

    required_figures = (
        "baseline_snapshots.png",
        "accuracy_vs_dt.png",
        "accuracy_vs_dt_loglog.png",
        "stability_heatmap.png",
        "unstable_example.png",
        "mean_concentration_diagnostics.png",
        "dt_max_comparison.png",
        "runtime_vs_dt.png",
        "efficiency_tradeoff.png",
        "best_method_by_tolerance.png",
        "pattern_comparison.png",
        "reference_convergence.png",
        "grid_sensitivity.png",
    )
    required_tables = (
        "accuracy_vs_dt.csv",
        "runtime_compare.csv",
        "stability_scan.csv",
        "dt_max_summary.csv",
        "best_method_by_tolerance.csv",
        "reference_convergence.csv",
        "loglog_error_slopes.csv",
        "stability_criteria.csv",
        "mean_concentration_diagnostics.csv",
        "runtime_environment.csv",
        "grid_sensitivity.csv",
    )
    paths = [FIGURES / name for name in required_figures] + [TABLES / name for name in required_tables]
    missing = [path for path in paths if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError("Missing or empty outputs: " + ", ".join(str(path) for path in missing))
    return paths


def run_all():
    """Run the complete but laptop-sized experiment suite."""

    ensure_dirs()
    print("1/10 Baseline pattern")
    run_baseline()
    print("2/10 Accuracy and efficiency")
    accuracy_rows = run_accuracy_experiment()
    print("3/10 Runtime comparison")
    run_runtime_comparison()
    print("4/10 Stability scan")
    stability_rows = run_stability_scan()
    summarize_stable_steps(stability_rows)
    print("5/10 Pattern comparison and failure example")
    run_pattern_comparison()
    run_unstable_example()
    print("6/10 Error-tolerance selection")
    run_tolerance_selection()
    print("7/10 Reference and log-log checks")
    run_reference_convergence()
    run_loglog_analysis(accuracy_rows)
    print("8/10 Stability diagnostics")
    write_stability_criteria()
    run_mean_concentration_diagnostics()
    print("9/10 Grid-size and runtime-environment checks")
    run_grid_size_sensitivity()
    write_runtime_environment()
    print("10/10 Output validation")
    outputs = validate_outputs()
    print(f"Done: {len(outputs)} report-facing files are present.")
    return outputs
