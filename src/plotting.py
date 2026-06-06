"""Publication-style plotting helpers for the experiments."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_snapshots(snapshots, path, title="Pattern formation snapshots"):
    fig, axes = plt.subplots(1, len(snapshots), figsize=(2.5 * len(snapshots), 2.8))
    if len(snapshots) == 1:
        axes = [axes]
    for ax, (step, _u, v) in zip(axes, snapshots):
        ax.imshow(v, cmap="magma", interpolation="nearest", vmin=0.0)
        ax.set_title(f"step {step}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_accuracy(rows, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method in ["euler", "rk4", "imex"]:
        subset = [r for r in rows if r["method"] == method and not r["unstable"]]
        ax.plot([r["dt"] for r in subset], [r["rmse_v"] for r in subset], marker="o", label=method.upper())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("dt")
    ax.set_ylabel("RMSE of v field")
    ax.set_title("Accuracy versus time step")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_efficiency(rows, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method in ["euler", "rk4", "imex"]:
        subset = [r for r in rows if r["method"] == method and not r["unstable"]]
        ax.plot([r["elapsed"] for r in subset], [r["rmse_v"] for r in subset], marker="o", label=method.upper())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("runtime (s)")
    ax.set_ylabel("RMSE of v field")
    ax.set_title("Accuracy-runtime tradeoff")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_runtime_vs_dt(rows, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method in ["euler", "rk4", "imex"]:
        subset = [r for r in rows if r["method"] == method and not r["unstable"]]
        ax.plot([r["dt"] for r in subset], [r["elapsed"] for r in subset], marker="o", label=method.upper())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("dt")
    ax.set_ylabel("runtime (s)")
    ax.set_title("Runtime versus time step (stable runs only)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_stability(rows, path):
    methods = ["euler", "rk4", "imex"]
    dts = sorted({r["dt"] for r in rows})
    mat = np.zeros((len(methods), len(dts)))
    for r in rows:
        mat[methods.index(r["method"]), dts.index(r["dt"])] = 0.0 if r["unstable"] else 1.0

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(dts)), [str(dt) for dt in dts])
    ax.set_yticks(range(len(methods)), [m.upper() for m in methods])
    ax.set_xlabel("dt")
    ax.set_title("Stability scan: green = stable, red = unstable")
    for i in range(len(methods)):
        for j in range(len(dts)):
            ax.text(j, i, "OK" if mat[i, j] else "FAIL", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_pattern_comparison(patterns, path):
    """Place all final concentration fields in one horizontal row."""

    fig, axes = plt.subplots(1, len(patterns), figsize=(3.1 * len(patterns), 3.2))
    if len(patterns) == 1:
        axes = [axes]
    for ax, (label, v) in zip(axes, patterns):
        ax.imshow(v, cmap="magma", interpolation="nearest", vmin=0.0)
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Pattern comparison under representative time steps")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_best_method_by_tolerance(rows, path):
    """Plot fastest feasible method under each error tolerance."""

    fig, ax = plt.subplots(figsize=(7, 4.2))
    feasible = [r for r in rows if r["best_method"] != "none"]
    if feasible:
        labels = [f"{r['tolerance']:.0e}" for r in feasible]
        runtimes = [r["elapsed"] for r in feasible]
        colors = [
            {"euler": "#4c78a8", "rk4": "#f58518", "imex": "#54a24b"}.get(r["best_method"], "#999999")
            for r in feasible
        ]
        bars = ax.bar(labels, runtimes, color=colors)
        for bar, row in zip(bars, feasible):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{row['best_method'].upper()}\ndt={row['dt']}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xlabel("RMSE tolerance for v field")
    ax.set_ylabel("runtime (s)")
    ax.set_title("Fastest stable method satisfying each error tolerance")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_dt_max(rows, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    methods = [r["method"].upper() for r in rows]
    values = [r["dt_max_stable"] for r in rows]
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    bars = ax.bar(methods, values, color=colors[: len(methods)])
    for bar, row in zip(bars, rows):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{row['dt_max_stable']}",
            ha="center",
            va="bottom",
        )
    ax.set_ylabel("largest stable dt in scan")
    ax.set_title("Practical stable time-step limit")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_unstable_example(stable_v, unstable_v, path, stable_label="Stable reference", unstable_label="Unstable run"):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    fields = [(stable_label, stable_v), (unstable_label, unstable_v)]
    for ax, (label, field) in zip(axes, fields):
        finite = np.where(np.isfinite(field), field, np.nan)
        im = ax.imshow(finite, cmap="magma", interpolation="nearest")
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Stable pattern versus numerical failure")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_reference_convergence(coarse_v, fine_v, path, coarse_dt, fine_dt):
    """Compare two RK4 reference fields and their difference."""

    difference = fine_v - coarse_v
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    fields = [
        (f"RK4 dt={coarse_dt}", coarse_v, "magma"),
        (f"RK4 dt={fine_dt}", fine_v, "magma"),
        ("fine - coarse", difference, "coolwarm"),
    ]
    for ax, (title, field, cmap) in zip(axes, fields):
        image = ax.imshow(field, cmap=cmap, interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Reference convergence check for final v field")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_loglog_accuracy(series, path):
    """Plot stable RMSE data and empirical log-log fits."""

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method, dts, errors, fitted_errors in series:
        ax.plot(dts, errors, marker="o", label=method.upper())
        if fitted_errors is not None:
            ax.plot(dts, fitted_errors, linestyle="--", alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("time step dt")
    ax.set_ylabel("RMSE of v field")
    ax.set_title("Log-log error versus time step (stable runs only)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_mean_concentrations(series, path):
    """Plot mean u and v as a diagnostic, not a conservation test."""

    colors = {"euler": "#4c78a8", "rk4": "#f58518", "imex": "#54a24b"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for item in series:
        style = "--" if item["failed"] else "-"
        label = f"{item['method'].upper()} dt={item['dt']}"
        axes[0].plot(item["times"], item["mean_u"], color=colors[item["method"]], linestyle=style, label=label)
        axes[1].plot(item["times"], item["mean_v"], color=colors[item["method"]], linestyle=style, label=label)
    for ax, ylabel in zip(axes, ["mean u", "mean v"]):
        ax.set_xlabel("time")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Mean concentration diagnostics (not a mass-conservation test)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_grid_sensitivity(rows, path):
    """Compare errors for two grid sizes while keeping dx fixed."""

    labels = []
    values = []
    colors = []
    color_map = {"euler": "#4c78a8", "rk4": "#f58518", "imex": "#54a24b"}
    for row in rows:
        if row["unstable"]:
            continue
        labels.append(f"{row['method'].upper()}\n{row['grid_size']}")
        values.append(row["rmse_v"])
        colors.append(color_map[row["method"]])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(labels, values, color=colors)
    ax.set_yscale("log")
    ax.set_ylabel("RMSE_v to same-grid RK4 reference")
    ax.set_title("Grid-size sensitivity check (dx fixed)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
