#!/usr/bin/env python3
"""Generate report graphs for the histogram equalization benchmark.

Reads nothing at runtime: the numbers are the ones from the unified
benchmark run of 2026-12-19 (results/benchmark_results.md, reproduced here
so the graphs are reproducible without re-running the benchmarks).

Usage:
    python scripts/make_graphs.py [--out results/graphs]

Writes PNG graphs (150 dpi) suitable for embedding in the report.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent

WORKERS = [1, 2, 4, 8, 16]
IMAGES = ["moon", "clock_motion", "camera", "coins", "page", "test"]

# Compute times in ms (mean of 20 runs; MPI: mean of 200 runs, slowest
# process, communication included).
OMP = {
    "moon":         {1: 0.2116, 2: 0.2072, 4: 0.2118, 8: 0.2107, 16: 0.2049},
    "clock_motion": {1: 0.0939, 2: 0.0914, 4: 0.0963, 8: 0.0973, 16: 0.0961},
    "camera":       {1: 0.2277, 2: 0.3076, 4: 0.2130, 8: 0.2184, 16: 0.2521},
    "coins":        {1: 0.0812, 2: 0.0779, 4: 0.0758, 8: 0.0766, 16: 0.0801},
    "page":         {1: 0.0539, 2: 0.0534, 4: 0.0535, 8: 0.0533, 16: 0.0557},
    "test":         {1: 4.1982, 2: 4.0105, 4: 4.1531, 8: 4.2517, 16: 4.0394},
}
MPI = {
    "moon":         {1: 0.2226, 2: 0.1391, 4: 0.1179, 8: 0.2461, 16: 0.6521},
    "clock_motion": {1: 0.1354, 2: 0.0659, 4: 0.0669, 8: 0.0984, 16: 0.1669},
    "camera":       {1: 0.2141, 2: 0.1530, 4: 0.1332, 8: 0.1256, 16: 0.2937},
    "coins":        {1: 0.0881, 2: 0.0593, 4: 0.0559, 8: 0.0806, 16: 0.1392},
    "page":         {1: 0.0554, 2: 0.0471, 4: 0.0540, 8: 0.0593, 16: 0.9808},
    "test":         {1: 3.6607, 2: 2.2449, 4: 1.6457, 8: 1.2894, 16: 2.1792},
}
SEQ_BEST = {
    "moon": 0.2371, "clock_motion": 0.1043, "camera": 0.2515,
    "coins": 0.0913, "page": 0.0614, "test": 3.3918,
}
IMAGE_SIZES = {
    "moon": "512x512", "clock_motion": "400x300", "camera": "512x512",
    "coins": "384x303", "page": "384x191", "test": "2000x1956",
}

# Sequential strong-scaling series (albert, PGM, mean of 5 runs).
ALBERT = [
    (512, 262144, 0.21),
    (1024, 1048576, 1.10),
    (2048, 4194304, 4.24),
    (4096, 16777216, 17.12),
    (8192, 67108864, 72.26),
]

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def best_config(times):
    """Return (best_ms, best_workers) for {workers: ms}."""
    w = min(times, key=times.get)
    return times[w], w


def plot_speedup(out_dir):
    """Speedup S(p) = T(1)/T(p) vs worker count, both implementations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, data, title in (
        (axes[0], OMP, "OpenMP (threads)"),
        (axes[1], MPI, "MPI (processes)"),
    ):
        for i, name in enumerate(IMAGES):
            t1 = data[name][1]
            s = [t1 / data[name][p] for p in WORKERS]
            ax.plot(WORKERS, s, marker="o", color=COLORS[i], label=name)
        ax.plot(WORKERS, WORKERS, "k--", linewidth=1, label="ideal S = p")
        ax.set_xscale("log", base=2)
        ax.set_xticks(WORKERS)
        ax.set_xticklabels(WORKERS)
        ax.set_xlabel("workers")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.axvspan(8, 16, color="red", alpha=0.05)
    axes[0].set_ylabel("speedup  S(p) = T(1) / T(p)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Speedup vs worker count (compute time, best per image set)",
                 fontsize=11)
    fig.tight_layout()
    path = out_dir / "speedup_vs_workers.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_efficiency(out_dir):
    """Efficiency E(p) = S(p)/p vs worker count."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, data, title in (
        (axes[0], OMP, "OpenMP (threads)"),
        (axes[1], MPI, "MPI (processes)"),
    ):
        for i, name in enumerate(IMAGES):
            t1 = data[name][1]
            e = [(t1 / data[name][p]) / p for p in WORKERS]
            ax.plot(WORKERS, e, marker="o", color=COLORS[i], label=name)
        ax.plot(WORKERS, [1.0] * len(WORKERS), "k--", linewidth=1,
                label="ideal E = 1")
        ax.set_xscale("log", base=2)
        ax.set_xticks(WORKERS)
        ax.set_xticklabels(WORKERS)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("workers")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("parallel efficiency  E(p) = S(p) / p")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Parallel efficiency vs worker count", fontsize=11)
    fig.tight_layout()
    path = out_dir / "efficiency_vs_workers.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_time_vs_workers(out_dir):
    """Compute time vs worker count (log-log) for both implementations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, data, title in (
        (axes[0], OMP, "OpenMP (threads)"),
        (axes[1], MPI, "MPI (processes)"),
    ):
        for i, name in enumerate(IMAGES):
            ax.plot(WORKERS, [data[name][p] for p in WORKERS], marker="o",
                    color=COLORS[i], label=f"{name} ({IMAGE_SIZES[name]})")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(WORKERS)
        ax.set_xticklabels(WORKERS)
        ax.set_xlabel("workers")
        ax.set_title(title)
        ax.grid(True, alpha=0.3, which="both")
    axes[0].set_ylabel("compute time (ms, log scale)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Compute time vs worker count", fontsize=11)
    fig.tight_layout()
    path = out_dir / "time_vs_workers.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_best_times(out_dir):
    """Bar chart: best-configuration compute time per image, 3 versions."""
    import math

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(IMAGES))
    width = 0.26
    seq = [SEQ_BEST[n] for n in IMAGES]
    omp = [best_config(OMP[n])[0] for n in IMAGES]
    mpi = [best_config(MPI[n])[0] for n in IMAGES]
    b1 = ax.bar([i - width for i in x], seq, width, label="Sequential",
                color="#4c72b0")
    b2 = ax.bar(list(x), omp, width, label="OpenMP (best)", color="#dd8452")
    b3 = ax.bar([i + width for i in x], mpi, width, label="MPI (best)",
                color="#55a868")
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{n}\n{IMAGE_SIZES[n]}" for n in IMAGES], fontsize=8)
    ax.set_ylabel("compute time (ms, log scale)")
    ax.set_title("Best-configuration compute time per image")
    ax.grid(True, axis="y", alpha=0.3, which="both")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                        textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=6, rotation=90)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "best_time_per_image.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_seq_scaling(out_dir):
    """Sequential strong scaling: compute time vs pixel count (log-log)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    px = [a[1] for a in ALBERT]
    ms = [a[2] for a in ALBERT]
    ax.plot(px, ms, marker="o", color="#4c72b0",
            label="measured (albert series)")
    # O(N) reference through the last point.
    ref = [ms[-1] * p / px[-1] for p in px]
    ax.plot(px, ref, "k--", linewidth=1, label="O(N) reference (linear)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("pixels")
    ax.set_ylabel("compute time (ms, log scale)")
    ax.set_title("Sequential strong scaling: ~1 ns/pixel, linear in N")
    for (side, n, t) in ALBERT:
        ns = t * 1e6 / n
        ax.annotate(f"{ns:.2f} ns/px", (n, t), textcoords="offset points",
                    xytext=(6, -10), fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "seq_scaling.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO / "results" / "graphs"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fn in (plot_speedup, plot_efficiency, plot_time_vs_workers,
               plot_best_times, plot_seq_scaling):
        path = fn(out_dir)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()