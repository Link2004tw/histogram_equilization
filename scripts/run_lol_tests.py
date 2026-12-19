#!/usr/bin/env python3
"""Test the three histogram-equalization pipelines on the LOL dataset.

Runs, on LOLdataset/{our485,eval15}/{low,high}:
  1. dataset audit (pairing, dimensions, RGB format);
  2. quality evaluation with the sequential binary on every low image
     (before/after statistics + PSNR/SSIM against the high reference);
  3. cross-implementation identity check (seq vs OpenMP vs MPI);
  4. full-dataset performance / scaling benchmark for all three versions.

Outputs go to results/lol/ (CSV, images, plots) and results/lol_report.md.
Requires numpy, Pillow and matplotlib (already used by scripts/make_graphs.py
and available in the current environment).

Usage:
    python scripts/run_lol_tests.py [--runs 20] [--seq-repeats 20]
                                    [--omp-threads 1,2,4,8,16]
                                    [--mpi-procs 1,2,4,8,16]
                                    [--mpi-launch 16]
                                    [--no-plots]
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
LOL = REPO / "LOLdataset"
OUT = REPO / "results" / "lol"
SPLITS = ["our485", "eval15"]

SEQ_EXE = REPO / "sequential" / "build" / "seq.exe"
OMP_EXE = REPO / "omp" / "build" / "omp.exe"
MPI_EXE = REPO / "mpi" / "build" / "Release" / "hpc-project-mpi.exe"


def log(msg):
    print(msg, flush=True)


def find_mpiexec():
    exe = shutil.which("mpiexec") or shutil.which("msmpexec")
    if exe:
        return exe
    fallback = Path(r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe")
    return str(fallback) if fallback.exists() else None


def run_cmd(cmd, timeout=3600, cwd=None, quiet=False):
    if not quiet:
        log("  $ " + " ".join(str(c) for c in cmd[:8]) +
            (" ..." if len(cmd) > 8 else ""))
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else str(REPO),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def parse_csv_ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def load_gray(path):
    """Load an image as uint8 grayscale using the project's (R+G+B)/3 rule."""
    with Image.open(path) as im:
        if im.mode == "L":
            return np.asarray(im, dtype=np.uint8)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint16)
        return ((rgb[:, :, 0] + rgb[:, :, 1] + rgb[:, :, 2]) // 3).astype(np.uint8)


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def image_stats(gray):
    """Basic histogram / contrast statistics of a uint8 grayscale image."""
    n = gray.size
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = counts / n
    nz = p[p > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    # 1 = perfectly uniform histogram, 0 = all mass in one bin
    uniformity = float(max(0.0, 1.0 - 0.5 * np.sum(np.abs(p - 1.0 / 256.0))))
    g = gray.astype(np.float64)
    return {
        "mean": float(g.mean()),
        "std": float(g.std()),
        "min": int(gray.min()),
        "max": int(gray.max()),
        "entropy": entropy,
        "uniformity": uniformity,
        "dark_frac": float(np.count_nonzero(gray < 32) / n),
    }


def psnr(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def ssim_block8(a, b):
    """Mean SSIM over 8x8 blocks (600x400 is an exact multiple of 8)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    h, w = a.shape
    bh, bw = h // 8, w // 8
    if bh == 0 or bw == 0:
        return float("nan")
    a = a[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    b = b[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = a.mean(axis=1)
    mu_b = b.mean(axis=1)
    var_a = a.var(axis=1)
    var_b = b.var(axis=1)
    cov = ((a - mu_a[:, None]) * (b - mu_b[:, None])).mean(axis=1)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def sorted_pngs(folder):
    files = [p.name for p in Path(folder).iterdir()
             if p.is_file() and p.suffix.lower() == ".png"
             and not p.name.startswith("._")]
    return sorted(files, key=lambda n: (0, int(Path(n).stem)) if Path(n).stem.isdigit()
                  else (1, Path(n).stem))


# ---------------------------------------------------------------------------
# 1. Dataset audit
# ---------------------------------------------------------------------------

def audit_dataset():
    log("== 1. Dataset audit ==")
    audit = {}
    for split in SPLITS:
        low_dir = LOL / split / "low"
        high_dir = LOL / split / "high"
        low = sorted_pngs(low_dir)
        high = sorted_pngs(high_dir)
        low_set, high_set = set(low), set(high)
        if low_set != high_set:
            log(f"  !! {split}: mismatched pairs: low-only={len(low_set - high_set)}, "
                f"high-only={len(high_set - low_set)}")
        dims = set()
        modes = set()
        for name in low:
            with Image.open(low_dir / name) as im:
                dims.add((im.width, im.height))
                modes.add(im.mode)
            if name in high_set:
                with Image.open(high_dir / name) as im:
                    dims.add((im.width, im.height))
                    modes.add(im.mode)
        size_mb = sum(p.stat().st_size for p in low_dir.glob("*.png")) / 1e6
        size_mb += sum(p.stat().st_size for p in high_dir.glob("*.png")) / 1e6
        audit[split] = {
            "low": len(low),
            "high": len(high),
            "pairs": len(low_set & high_set),
            "dims": sorted(dims),
            "modes": sorted(modes),
            "size_mb": size_mb,
        }
        log(f"  {split}: low={len(low)}, high={len(high)}, "
            f"pairs={len(low_set & high_set)}, dims={sorted(dims)}, "
            f"modes={sorted(modes)}, {size_mb:.1f} MB")
    return audit


# ---------------------------------------------------------------------------
# 2. Quality evaluation (sequential on all low images)
# ---------------------------------------------------------------------------

def quality_evaluation(seq_repeats):
    log(f"== 2. Quality evaluation (sequential, repeat={seq_repeats}) ==")
    records = []
    for split in SPLITS:
        low_dir = LOL / split / "low"
        high_dir = LOL / split / "high"
        eq_dir = OUT / "equalized" / split
        eq_dir.mkdir(parents=True, exist_ok=True)
        names = sorted_pngs(low_dir)
        for idx, name in enumerate(names, 1):
            low_path = low_dir / name
            high_path = high_dir / name
            eq_path = eq_dir / name
            rc, out = run_cmd(
                [SEQ_EXE, low_path, eq_path, "--repeat", seq_repeats, "--quiet"],
                timeout=120, quiet=True)
            if rc != 0:
                log(f"  !! seq failed on {split}/{name}: rc={rc}\n{out[:300]}")
                continue
            m = re.search(
                r"compute_ms=([\d.eE+-]+),compute_ms_min=([\d.eE+-]+),"
                r"total_ms=([\d.eE+-]+),checksum=(0x[0-9a-fA-F]+)", out)
            if not m:
                log(f"  !! cannot parse seq RESULT line for {split}/{name}")
                continue
            compute_ms, compute_min_ms, total_ms, checksum = (
                float(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4))

            low_g = load_gray(low_path)
            high_g = load_gray(high_path)
            eq_g = load_gray(eq_path)
            ls = image_stats(low_g)
            hs = image_stats(high_g)
            es = image_stats(eq_g)
            p_lh = psnr(low_g, high_g)
            p_eh = psnr(eq_g, high_g)
            s_lh = ssim_block8(low_g, high_g)
            s_eh = ssim_block8(eq_g, high_g)

            records.append({
                "split": split,
                "name": name,
                "width": int(low_g.shape[1]),
                "height": int(low_g.shape[0]),
                "seq_compute_ms": compute_ms,
                "seq_compute_min_ms": compute_min_ms,
                "seq_total_ms": total_ms,
                "checksum": checksum,
                "low_mean": ls["mean"],
                "low_std": ls["std"],
                "low_entropy": ls["entropy"],
                "low_uniformity": ls["uniformity"],
                "low_dark_frac": ls["dark_frac"],
                "high_mean": hs["mean"],
                "high_std": hs["std"],
                "high_entropy": hs["entropy"],
                "high_uniformity": hs["uniformity"],
                "high_dark_frac": hs["dark_frac"],
                "eq_mean": es["mean"],
                "eq_std": es["std"],
                "eq_min": es["min"],
                "eq_max": es["max"],
                "eq_entropy": es["entropy"],
                "eq_uniformity": es["uniformity"],
                "eq_dark_frac": es["dark_frac"],
                "psnr_low_high": p_lh,
                "psnr_eq_high": p_eh,
                "delta_psnr": p_eh - p_lh,
                "ssim_low_high": s_lh,
                "ssim_eq_high": s_eh,
                "delta_ssim": s_eh - s_lh,
            })
            if idx % 100 == 0 or idx == len(names):
                log(f"  {split}: {idx}/{len(names)} done")

    csv_path = OUT / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    log(f"  metrics written to {csv_path} ({len(records)} images)")
    return records


# ---------------------------------------------------------------------------
# 3/4. OpenMP and MPI full-dataset runs (identity + timings)
# ---------------------------------------------------------------------------

def write_list_file(split, names, suffix):
    list_dir = OUT / "lists"
    list_dir.mkdir(parents=True, exist_ok=True)
    p = list_dir / f"{split}_{suffix}.txt"
    p.write_text("\n".join(names) + "\n", encoding="utf-8")
    return p


def parse_omp_output(out):
    """Return {image_name: {threads: ms}} from omp.exe stdout."""
    data = {}
    current = None
    for line in out.splitlines():
        m = re.match(r"^Image: (.+)\.png\s*$", line)
        if m:
            current = m.group(1) + ".png"
            data.setdefault(current, {})
            continue
        if current is None:
            continue
        m = re.match(r"^Threads: (\d+) \| Time: ([\d.eE+-]+) ms", line)
        if m:
            data[current][int(m.group(1))] = float(m.group(2))
    return data


def parse_mpi_output(out):
    """Return {image_name: {procs: ms}} from mpi.exe (rank 0) stdout."""
    data = {}
    current = None
    for line in out.splitlines():
        m = re.match(r"^Image: (.+)\.png\s*$", line)
        if m:
            current = m.group(1) + ".png"
            data.setdefault(current, {})
            continue
        if current is None:
            continue
        m = re.match(r"^Processes: (\d+) \| Time: ([\d.eE+-]+) ms", line)
        if m:
            data[current][int(m.group(1))] = float(m.group(2))
    return data


def run_omp_full(threads, runs):
    log(f"== 3a. OpenMP full dataset (threads={threads}, runs={runs}) ==")
    omp_data = {}
    for split in SPLITS:
        low_dir = LOL / split / "low"
        out_dir = OUT / "omp_out" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        names = sorted_pngs(low_dir)
        list_path = write_list_file(split, names, "omp")
        cmd = [OMP_EXE, "--no-gui", "--no-original",
               "--input-dir", low_dir, "--output-dir", out_dir,
               "--list", list_path,
               "--threads", ",".join(str(t) for t in threads),
               "--runs", str(runs)]
        t0 = time.time()
        rc, out = run_cmd(cmd, timeout=3600)
        if rc != 0:
            log(f"  !! omp exited {rc}: {out[-500:]}")
        parsed = parse_omp_output(out)
        omp_data[split] = parsed
        missing = [n for n in names if n not in parsed or not parsed[n]]
        log(f"  {split}: parsed {len(parsed)}/{len(names)} images, "
            f"{len(missing)} missing, {time.time() - t0:.1f} s")
    return omp_data


def run_mpi_full(procs, launch_procs, runs):
    log(f"== 3b. MPI full dataset (procs={procs}, launch -n {launch_procs}, runs={runs}) ==")
    mpiexec = find_mpiexec()
    if not mpiexec:
        log("  !! mpiexec not found; skipping MPI")
        return {}
    mpi_data = {}
    for split in SPLITS:
        low_dir = LOL / split / "low"
        out_dir = OUT / "mpi_out" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        names = sorted_pngs(low_dir)
        list_path = write_list_file(split, names, "mpi")
        cmd = [mpiexec, "-n", str(launch_procs), MPI_EXE,
               "--no-original",
               "--input-dir", low_dir, "--output-dir", out_dir,
               "--list", list_path,
               "--procs", ",".join(str(p) for p in procs),
               "--runs", str(runs)]
        t0 = time.time()
        rc, out = run_cmd(cmd, timeout=3600)
        if rc != 0:
            log(f"  !! mpi exited {rc}: {out[-500:]}")
        parsed = parse_mpi_output(out)
        mpi_data[split] = parsed
        missing = [n for n in names if n not in parsed or not parsed[n]]
        log(f"  {split}: parsed {len(parsed)}/{len(names)} images, "
            f"{len(missing)} missing, {time.time() - t0:.1f} s")
    return mpi_data


# ---------------------------------------------------------------------------
# 3. Identity check
# ---------------------------------------------------------------------------

def identity_check():
    log("== 3c. Identity check (seq vs OpenMP vs MPI) ==")
    summary = {}
    for split in SPLITS:
        eq_dir = OUT / "equalized" / split
        omp_dir = OUT / "omp_out" / split
        mpi_dir = OUT / "mpi_out" / split
        names = sorted_pngs(LOL / split / "low")
        mismatches_omp = 0
        mismatches_mpi = 0
        missing_omp = 0
        missing_mpi = 0
        maxdiff_omp = 0
        maxdiff_mpi = 0
        for name in names:
            seq_path = eq_dir / name
            omp_path = omp_dir / (Path(name).stem + "_equalized.png")
            mpi_path = mpi_dir / (Path(name).stem + "_equalized.png")
            if not seq_path.exists():
                continue
            seq_g = load_gray(seq_path)
            if not omp_path.exists():
                missing_omp += 1
            else:
                omp_g = load_gray(omp_path)
                if omp_g.shape != seq_g.shape:
                    mismatches_omp += 1
                    maxdiff_omp = max(maxdiff_omp, 255)
                else:
                    d = int(np.abs(seq_g.astype(np.int16) - omp_g.astype(np.int16)).max())
                    maxdiff_omp = max(maxdiff_omp, d)
                    if d != 0:
                        mismatches_omp += 1
            if not mpi_path.exists():
                missing_mpi += 1
            else:
                mpi_g = load_gray(mpi_path)
                if mpi_g.shape != seq_g.shape:
                    mismatches_mpi += 1
                    maxdiff_mpi = max(maxdiff_mpi, 255)
                else:
                    d = int(np.abs(seq_g.astype(np.int16) - mpi_g.astype(np.int16)).max())
                    maxdiff_mpi = max(maxdiff_mpi, d)
                    if d != 0:
                        mismatches_mpi += 1
        summary[split] = {
            "images": len(names),
            "mismatches_omp": mismatches_omp,
            "mismatches_mpi": mismatches_mpi,
            "missing_omp": missing_omp,
            "missing_mpi": missing_mpi,
            "maxdiff_omp": maxdiff_omp,
            "maxdiff_mpi": maxdiff_mpi,
        }
        log(f"  {split}: {len(names)} images | OMP mismatches={mismatches_omp} "
            f"(missing {missing_omp}, maxdiff {maxdiff_omp}) | "
            f"MPI mismatches={mismatches_mpi} (missing {missing_mpi}, "
            f"maxdiff {maxdiff_mpi})")
    return summary


# ---------------------------------------------------------------------------
# 5. Plots and report
# ---------------------------------------------------------------------------

def make_quality_plots(records, enabled=True):
    """Quality summary plots computed from the per-image metrics records."""
    if not enabled:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graph_dir = OUT / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)

    def col(key):
        return np.array([float(r[key]) for r in records])

    low_mean, eq_mean, high_mean = col("low_mean"), col("eq_mean"), col("high_mean")
    low_std, eq_std, high_std = col("low_std"), col("eq_std"), col("high_std")
    psnr_low, psnr_eq = col("psnr_low_high"), col("psnr_eq_high")
    ssim_low, ssim_eq = col("ssim_low_high"), col("ssim_eq_high")
    delta_psnr, delta_ssim = col("delta_psnr"), col("delta_ssim")

    # ---- Figure 1: 2x2 quality summary --------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    bins = np.linspace(min(psnr_low.min(), psnr_eq.min()),
                       max(psnr_low.max(), psnr_eq.max()), 32)
    ax.hist(psnr_low, bins=bins, density=True, alpha=0.55, color="#555555",
            label=f"Low input (mean {psnr_low.mean():.2f} dB)")
    ax.hist(psnr_eq, bins=bins, density=True, alpha=0.55, color="#d62728",
            label=f"Equalized (mean {psnr_eq.mean():.2f} dB)")
    ax.axvline(psnr_low.mean(), color="#333333", linestyle="--", linewidth=1)
    ax.axvline(psnr_eq.mean(), color="#a61c1c", linestyle="--", linewidth=1)
    ax.set_xlabel("PSNR vs high reference (dB)")
    ax.set_ylabel("Density")
    ax.set_title("(a) PSNR against high reference")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    bins = np.linspace(0.0, 1.0, 31)
    ax.hist(ssim_low, bins=bins, density=True, alpha=0.55, color="#555555",
            label=f"Low input (mean {ssim_low.mean():.3f})")
    ax.hist(ssim_eq, bins=bins, density=True, alpha=0.55, color="#d62728",
            label=f"Equalized (mean {ssim_eq.mean():.3f})")
    ax.axvline(ssim_low.mean(), color="#333333", linestyle="--", linewidth=1)
    ax.axvline(ssim_eq.mean(), color="#a61c1c", linestyle="--", linewidth=1)
    ax.set_xlabel("SSIM vs high reference (8×8 blocks)")
    ax.set_ylabel("Density")
    ax.set_title("(b) SSIM against high reference")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    def add_boxplot(ax, datasets, colors, title, ylabel):
        bp = ax.boxplot(datasets, tick_labels=["Low input", "Equalized", "High reference"],
                        patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")

    add_boxplot(axes[1, 0], [low_mean, eq_mean, high_mean],
                ["#777777", "#d62728", "#1f77b4"],
                "(c) Mean intensity per image", "Mean gray intensity (0-255)")
    add_boxplot(axes[1, 1], [low_std, eq_std, high_std],
                ["#777777", "#d62728", "#1f77b4"],
                "(d) Contrast (gray std) per image", "Gray standard deviation")

    fig.suptitle(f"LOL dataset quality summary (n={len(records)} images)")
    fig.tight_layout()
    quality_path = graph_dir / "lol_quality_metrics.png"
    fig.savefig(quality_path, dpi=130)
    plt.close(fig)

    # ---- Figure 2: PSNR/SSIM gain vs input brightness -----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for split, marker, color in (("our485", "o", "#1f77b4"), ("eval15", "^", "#ff7f0e")):
        mask = np.array([r["split"] == split for r in records])
        if not mask.any():
            continue
        axes[0].scatter(low_mean[mask], delta_psnr[mask], s=8 if split == "our485" else 22,
                        marker=marker, alpha=0.45 if split == "our485" else 0.9,
                        color=color, label=split)
        axes[1].scatter(low_mean[mask], delta_ssim[mask], s=8 if split == "our485" else 22,
                        marker=marker, alpha=0.45 if split == "our485" else 0.9,
                        color=color, label=split)
    axes[0].axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    axes[1].axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_xlabel("Low input mean intensity")
    axes[0].set_ylabel("PSNR change vs high (dB)")
    axes[0].set_title("(a) PSNR gain vs input brightness")
    axes[1].set_xlabel("Low input mean intensity")
    axes[1].set_ylabel("SSIM change vs high")
    axes[1].set_title("(b) SSIM gain vs input brightness")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Effect of histogram equalization vs low-light image brightness")
    fig.tight_layout()
    scatter_path = graph_dir / "lol_psnr_gain_vs_brightness.png"
    fig.savefig(scatter_path, dpi=130)
    plt.close(fig)
    log(f"  saved quality plots: {quality_path.name}, {scatter_path.name}")
    return [quality_path, scatter_path]


def make_aggregate_histogram_plot():
    """Mean histogram of all 500 images: low input vs equalized vs high."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graph_dir = OUT / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    low_hist = np.zeros(256)
    eq_hist = np.zeros(256)
    high_hist = np.zeros(256)
    n = 0
    for split in SPLITS:
        low_dir = LOL / split / "low"
        high_dir = LOL / split / "high"
        eq_dir = OUT / "equalized" / split
        for name in sorted_pngs(low_dir):
            eq_path = eq_dir / name
            if not eq_path.exists():
                continue
            low_g = load_gray(low_dir / name)
            eq_g = load_gray(eq_path)
            high_g = load_gray(high_dir / name)
            low_hist += np.bincount(low_g.ravel(), minlength=256) / low_g.size
            eq_hist += np.bincount(eq_g.ravel(), minlength=256) / eq_g.size
            high_hist += np.bincount(high_g.ravel(), minlength=256) / high_g.size
            n += 1
    if n == 0:
        return None
    low_hist /= n
    eq_hist /= n
    high_hist /= n
    bins = np.arange(256)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, logy in ((axes[0], False), (axes[1], True)):
        ax.step(bins, low_hist, where="mid", color="#555555", label="Low input")
        ax.step(bins, eq_hist, where="mid", color="#d62728", label="Equalized")
        ax.step(bins, high_hist, where="mid", color="#1f77b4", linestyle="--",
                label="High reference")
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 5e-2)
        ax.set_xlim(0, 255)
        ax.set_xlabel("Gray intensity")
        ax.set_ylabel("Mean fraction of pixels" + (" (log)" if logy else ""))
        ax.set_title("Mean histogram, log scale" if logy else "Mean histogram")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Aggregate histogram before/after (all {n} LOL images)")
    fig.tight_layout()
    hist_path = graph_dir / "lol_aggregate_histograms.png"
    fig.savefig(hist_path, dpi=130)
    plt.close(fig)
    log(f"  saved aggregate histogram plot: {hist_path.name}")
    return hist_path


def make_plots(records, omp_data, mpi_data, omp_threads, mpi_procs, enabled):
    if not enabled:
        return []
    log("== 5. Generating plots and sample screenshots ==")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample_dir = OUT / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    graph_dir = OUT / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    make_quality_plots(records, enabled)
    make_aggregate_histogram_plot()
    artifacts = []

    def pick(rec, key):
        return rec["split"], rec["name"]

    # Representative images: darkest, median brightness, brightest,
    # best and worst PSNR change versus the high reference.
    by_mean = sorted(records, key=lambda r: r["low_mean"])
    candidates = [
        ("darkest", by_mean[0]),
        ("median brightness", by_mean[len(by_mean) // 2]),
        ("brightest", by_mean[-1]),
        ("best PSNR change", max(records, key=lambda r: r["delta_psnr"])),
        ("worst PSNR change", min(records, key=lambda r: r["delta_psnr"])),
    ]
    seen = set()
    picked = []
    for label, rec in candidates:
        key = (rec["split"], rec["name"])
        if key in seen:
            continue
        seen.add(key)
        picked.append((label, rec))

    for label, rec in picked:
        split, name = rec["split"], rec["name"]
        low_path = LOL / split / "low" / name
        high_path = LOL / split / "high" / name
        eq_path = OUT / "equalized" / split / name
        low_rgb = load_rgb(low_path)
        high_rgb = load_rgb(high_path)
        low_g = load_gray(low_path)
        eq_g = load_gray(eq_path)
        high_g = load_gray(high_path)

        # montage
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        axes[0].imshow(low_rgb)
        axes[0].set_title(f"Low input\nmean={rec['low_mean']:.1f}, std={rec['low_std']:.1f}")
        axes[1].imshow(eq_g, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title(f"Equalized (seq)\nmean={rec['eq_mean']:.1f}, std={rec['eq_std']:.1f}")
        axes[2].imshow(high_rgb)
        axes[2].set_title(f"High reference\nmean={rec['high_mean']:.1f}, std={rec['high_std']:.1f}")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{split}/{name} — {label}")
        fig.tight_layout()
        montage_path = sample_dir / f"{split}_{Path(name).stem}_montage.png"
        fig.savefig(montage_path, dpi=110)
        plt.close(fig)
        artifacts.append((montage_path, f"{split}/{name} ({label})", rec))

        # before/after histogram
        fig, ax = plt.subplots(figsize=(8, 3.6))
        bins = np.arange(256)
        p_low = np.bincount(low_g.ravel(), minlength=256) / low_g.size
        p_eq = np.bincount(eq_g.ravel(), minlength=256) / eq_g.size
        p_high = np.bincount(high_g.ravel(), minlength=256) / high_g.size
        ax.step(bins, p_low, where="mid", label="Low input", color="#555555")
        ax.step(bins, p_eq, where="mid", label="Equalized", color="#d62728")
        ax.step(bins, p_high, where="mid", label="High reference", color="#1f77b4",
                linestyle="--", alpha=0.8)
        ax.set_xlim(0, 255)
        ax.set_xlabel("Gray intensity")
        ax.set_ylabel("Fraction of pixels")
        ax.set_title(f"Histogram before/after — {split}/{name} ({label})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        hist_path = sample_dir / f"{split}_{Path(name).stem}_hist.png"
        fig.savefig(hist_path, dpi=110)
        plt.close(fig)
        artifacts.append((hist_path, f"{split}/{name} ({label})", rec))

    # Scaling plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, data, workers, label, color in (
        (axes[0], omp_data, omp_threads, "OpenMP (threads)", "#d62728"),
        (axes[1], mpi_data, mpi_procs, "MPI (processes)", "#1f77b4"),
    ):
        means = []
        for w in workers:
            vals = []
            for split in SPLITS:
                for times in data.get(split, {}).values():
                    if w in times:
                        vals.append(times[w])
            means.append(float(np.mean(vals)) if vals else float("nan"))
        ax.plot(workers, means, marker="o", color=color, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(workers)
        ax.set_xticklabels([str(w) for w in workers])
        ax.set_xlabel("Workers")
        ax.set_ylabel("Mean compute time per image (ms)")
        ax.set_title(f"LOL 600×400 — {label}")
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    scale_path = graph_dir / "lol_time_vs_workers.png"
    fig.savefig(scale_path, dpi=120)
    plt.close(fig)

    log(f"  saved {len(artifacts)} sample artifacts in {sample_dir}")
    return artifacts


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def median(rows, key):
    return float(np.median([r[key] for r in rows]))


def scaling_rows(data, workers):
    """Aggregate per-image timings into one row per worker count."""
    rows = []
    t1 = None
    for w in workers:
        vals = []
        for split in SPLITS:
            for times in data.get(split, {}).values():
                if w in times:
                    vals.append(times[w])
        if not vals:
            rows.append({"workers": w, "n": 0, "mean": None, "median": None,
                         "speedup": None, "efficiency": None})
            continue
        m = float(np.mean(vals))
        if t1 is None:
            t1 = m
        speedup = t1 / m if m > 0 else None
        rows.append({
            "workers": w,
            "n": len(vals),
            "mean": m,
            "median": float(np.median(vals)),
            "speedup": speedup,
            "efficiency": (speedup / w) if speedup is not None else None,
        })
    return rows


def write_report(audit, records, omp_data, mpi_data, identity, artifacts,
                 args, elapsed_s):
    lines = []
    lines.append("# LOL Dataset Test Report — Histogram Equalization")
    lines.append("")
    lines.append(f"Generated {date.today().isoformat()} by `scripts/run_lol_tests.py` "
                 f"(total wall time {elapsed_s:.1f} s).")
    lines.append("")
    lines.append("Dataset: `LOLdataset/` — low-light (`low/`) and normal-light "
                 "(`high/`) paired 600×400 RGB PNG images.")
    lines.append("")

    # --- audit ---------------------------------------------------------
    lines.append("## 1. Dataset audit")
    lines.append("")
    lines.append("| Split | Low files | High files | Paired | Dimensions | Mode | Size (MB) |")
    lines.append("|---|---:|---:|---:|---|---|---:|")
    for split in SPLITS:
        a = audit[split]
        dims = ", ".join(f"{w}x{h}" for w, h in a["dims"])
        lines.append(f"| {split} | {a['low']} | {a['high']} | {a['pairs']} | "
                     f"{dims} | {', '.join(a['modes'])} | {a['size_mb']:.1f} |")
    lines.append("")
    lines.append("(`LOLdataset/__MACOSX/`, `.DS_Store` and `._*` AppleDouble files "
                 "were excluded. `LOLdataset/` is git-ignored.)")
    lines.append("")

    # --- quality -------------------------------------------------------
    lines.append("## 2. Quality evaluation (sequential, all images)")
    lines.append("")
    lines.append(f"All {len(records)} low-light images were equalized with "
                 f"`sequential/build/seq.exe` (`--repeat {args.seq_repeats}`), "
                 "grayscale conversion `(R+G+B)/3`; the high image is converted "
                 "to grayscale the same way.")
    lines.append("")
    lines.append("| Metric | Low input | Equalized | High reference |")
    lines.append("|---|---:|---:|---:|")
    def stat_row(label, key):
        return (f"| {label} | {mean(records, 'low_' + key):.2f} | "
                f"{mean(records, 'eq_' + key):.2f} | "
                f"{mean(records, 'high_' + key):.2f} |")
    lines.append(stat_row("Mean intensity", "mean"))
    lines.append(stat_row("Contrast (std)", "std"))
    lines.append(stat_row("Entropy (bits)", "entropy"))
    lines.append(stat_row("Histogram uniformity (1=flat)", "uniformity"))
    lines.append(f"| Dark-pixel fraction (<32) | {mean(records, 'low_dark_frac') * 100:.1f}% | "
                 f"{mean(records, 'eq_dark_frac') * 100:.1f}% | "
                 f"{mean(records, 'high_dark_frac') * 100:.1f}% |")
    lines.append("")
    lines.append("Reference-based metrics against `high/` (grayscale):"
                 )
    lines.append("")
    lines.append("| Metric vs high | Low input | Equalized | Change |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| PSNR (dB) | {mean(records, 'psnr_low_high'):.2f} | "
                 f"{mean(records, 'psnr_eq_high'):.2f} | "
                 f"{mean(records, 'delta_psnr'):+.2f} |")
    lines.append(f"| SSIM (8×8 blocks) | {mean(records, 'ssim_low_high'):.4f} | "
                 f"{mean(records, 'ssim_eq_high'):.4f} | "
                 f"{mean(records, 'delta_ssim'):+.4f} |")
    lines.append("")
    lines.append("Per-image metrics (all columns, mean of "
                 f"{args.seq_repeats} seq runs) are in `lol/metrics.csv`.")
    lines.append("")
    lines.append("Note: global histogram equalization maximizes contrast by "
                 "flattening the histogram. It does not reconstruct the exposure "
                 "of the high reference, so PSNR/SSIM against `high/` is a "
                 "reference-similarity check, not a perceptual quality score; "
                 "the montages/histograms show the actual before/after result.")
    lines.append("")

    # --- identity ------------------------------------------------------
    lines.append("## 3. Cross-implementation identity (all images)")
    lines.append("")
    lines.append("All three versions ran on every low-light image "
                 "(OpenMP and MPI output PNGs compared pixel-by-pixel against "
                 "the sequential output):")
    lines.append("")
    lines.append("| Split | Images | OpenMP mismatches | OpenMP max diff | MPI mismatches | MPI max diff |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for split in SPLITS:
        s = identity[split]
        lines.append(f"| {split} | {s['images']} | {s['mismatches_omp']} "
                     f"(missing {s['missing_omp']}) | {s['maxdiff_omp']} | "
                     f"{s['mismatches_mpi']} (missing {s['missing_mpi']}) | "
                     f"{s['maxdiff_mpi']} |")
    lines.append("")

    # --- performance ---------------------------------------------------
    lines.append("## 4. Performance on LOL (600×400, 240,000 px/image)")
    lines.append("")
    seq_ms = [r["seq_compute_ms"] for r in records]
    seq_total = [r["seq_total_ms"] for r in records]
    lines.append("### 4.1 Sequential")
    lines.append("")
    lines.append(f"- {len(records)} images, `--repeat {args.seq_repeats}` compute time each.")
    lines.append(f"- Compute per image: mean {np.mean(seq_ms):.4f} ms, "
                 f"median {np.median(seq_ms):.4f} ms, min {np.min(seq_ms):.4f} ms, "
                 f"max {np.max(seq_ms):.4f} ms "
                 f"({np.mean(seq_ms) * 1e6 / 240000:.2f} ns/pixel).")
    lines.append(f"- Total (load + compute + save) per image: mean "
                 f"{np.mean(seq_total):.2f} ms.")
    lines.append("")
    lines.append("### 4.2 OpenMP scaling (all images, "
                 f"runs={args.runs})")
    lines.append("")
    lines.append("| Threads | Images | Mean ms | Median ms | Speedup | Efficiency |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    omp_rows = scaling_rows(omp_data, args.omp_threads)
    for r in omp_rows:
        if r["mean"] is None:
            lines.append(f"| {r['workers']} | 0 | n/a | n/a | n/a | n/a |")
        else:
            lines.append(f"| {r['workers']} | {r['n']} | {r['mean']:.4f} | "
                         f"{r['median']:.4f} | {r['speedup']:.3f}× | "
                         f"{r['efficiency'] * 100:.1f}% |")
    lines.append("")
    lines.append("### 4.3 MPI scaling (all images, "
                 f"launched with `mpiexec -n {args.mpi_launch}`, runs={args.runs})")
    lines.append("")
    lines.append("| Processes | Images | Mean ms | Median ms | Speedup | Efficiency |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    mpi_rows = scaling_rows(mpi_data, args.mpi_procs)
    for r in mpi_rows:
        if r["mean"] is None:
            lines.append(f"| {r['workers']} | 0 | n/a | n/a | n/a | n/a |")
        else:
            lines.append(f"| {r['workers']} | {r['n']} | {r['mean']:.4f} | "
                         f"{r['median']:.4f} | {r['speedup']:.3f}× | "
                         f"{r['efficiency'] * 100:.1f}% |")
    lines.append("")
    lines.append("Times are compute-only (image I/O excluded); OpenMP and MPI "
                 "report the mean of repeated in-process runs per image. "
                 "The images are small (240k px), so per-call/thread and "
                 "communication overhead limit scaling; compare with the "
                 "existing `Data/Input` results in `data.md`.")
    lines.append("")

    # --- samples -------------------------------------------------------
    if artifacts:
        lines.append("## 5. Representative samples (for report screenshots)")
        lines.append("")
        seen_m = set()
        for path, label, rec in artifacts:
            rel = path.relative_to(REPO / "results").as_posix()
            if path.name.endswith("_montage.png"):
                lines.append(f"### {label}")
                lines.append("")
                lines.append(f"Low mean {rec['low_mean']:.1f} → equalized "
                             f"{rec['eq_mean']:.1f} → high {rec['high_mean']:.1f}; "
                             f"PSNR vs high {rec['psnr_low_high']:.2f} → "
                             f"{rec['psnr_eq_high']:.2f} dB; SSIM "
                             f"{rec['ssim_low_high']:.3f} → {rec['ssim_eq_high']:.3f}.")
                lines.append("")
                lines.append(f"![{label} montage]({rel})")
                lines.append("")
            else:
                lines.append(f"![{label} histogram]({rel})")
                lines.append("")
        lines.append(f"Scaling plot: `lol/graphs/lol_time_vs_workers.png`.")
        lines.append("")

    lines.append("## Files")
    lines.append("")
    lines.append("- `results/lol/metrics.csv` — per-image quality + seq timing metrics")
    lines.append("- `results/lol/equalized/<split>/` — sequential equalized PNGs")
    lines.append("- `results/lol/omp_out/<split>/`, `results/lol/mpi_out/<split>/` — "
                 "OpenMP/MPI equalized PNGs")
    lines.append("- `results/lol/samples/` — montages and before/after histograms")
    lines.append("- `results/lol/graphs/` — scaling plot")
    lines.append("")

    report_path = REPO / "results" / "lol_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"Report written to {report_path}")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=20,
                    help="in-process repeats for OMP/MPI timing (default 20)")
    ap.add_argument("--seq-repeats", type=int, default=20,
                    help="seq --repeat for sequential timing (default 20)")
    ap.add_argument("--omp-threads", default="1,2,4,8,16")
    ap.add_argument("--mpi-procs", default="1,2,4,8,16")
    ap.add_argument("--mpi-launch", type=int, default=16,
                    help="mpiexec -n count (default 16)")
    ap.add_argument("--no-plots", action="store_true",
                    help="skip matplotlib plots/sample images")
    args = ap.parse_args()
    args.omp_threads = parse_csv_ints(args.omp_threads)
    args.mpi_procs = parse_csv_ints(args.mpi_procs)

    for exe in (SEQ_EXE, OMP_EXE, MPI_EXE):
        if not exe.exists():
            sys.exit(f"error: missing binary {exe} (build all three first)")

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    audit = audit_dataset()
    records = quality_evaluation(args.seq_repeats)
    if not records:
        sys.exit("error: no quality records produced")

    omp_data = run_omp_full(args.omp_threads, args.runs)
    mpi_data = run_mpi_full(args.mpi_procs, args.mpi_launch, args.runs)
    identity = identity_check()
    artifacts = make_plots(records, omp_data, mpi_data, args.omp_threads,
                           args.mpi_procs, not args.no_plots)
    write_report(audit, records, omp_data, mpi_data, identity, artifacts,
                 args, time.time() - t0)
    log(f"All done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
