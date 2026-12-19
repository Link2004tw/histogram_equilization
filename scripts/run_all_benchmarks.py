#!/usr/bin/env python3
"""Build and benchmark all three histogram equalization implementations.

Runs the sequential, OpenMP and MPI versions on the same image set
(Data/Input/*.png) and writes a markdown table of the measured compute
times to results/benchmark_results.md.

Usage:
    python scripts/run_all_benchmarks.py [--skip-build] [--mpi-procs N]
                                         [--seq-repeats N] [--out PATH]

Only the Python standard library is used.
"""

import argparse
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Canonical image order (same as the omp and mpi programs use)
IMAGES = ["moon", "clock_motion", "camera", "coins", "page", "test"]

OMP_THREADS = [1, 2, 4, 8, 16]
MPI_PROCS = [1, 2, 4, 8, 16]


def log(msg):
    print(msg, flush=True)


def run(cmd, cwd=None, timeout=3600):
    """Run a command, capture output, return (returncode, text)."""
    log(f"  $ {' '.join(str(c) for c in cmd)}  (cwd={cwd or REPO})")
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        errors="replace",
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


# --------------------------------------------------------------------------
# Toolchain discovery
# --------------------------------------------------------------------------

def find_vswhere():
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    p = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    return p if p.exists() else None


def find_cmake():
    exe = shutil.which("cmake")
    if exe:
        return exe
    # Fall back to the CMake bundled with Visual Studio
    for root in (r"C:\Program Files\Microsoft Visual Studio",
                 r"C:\Program Files (x86)\Microsoft Visual Studio"):
        hits = sorted(Path(root).glob(
            "*/*/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"))
        for h in hits:
            if h.exists():
                return str(h)
    return None


def find_mpiexec():
    exe = shutil.which("mpiexec") or shutil.which("msmpexec")
    if exe:
        return exe
    fallback = Path(r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe")
    return str(fallback) if fallback.exists() else None


# --------------------------------------------------------------------------
# Builds
# --------------------------------------------------------------------------

def build_all():
    log("== Building ==")

    log("[1/3] sequential (build.bat)")
    rc, out = run(["cmd", "/c", REPO / "sequential" / "build.bat"], timeout=900)
    if rc != 0 or not (REPO / "sequential" / "build" / "seq.exe").exists():
        sys.exit(f"sequential build failed:\n{out}")

    log("[2/3] OpenMP (build.bat, cl /clr /O2)")
    rc, out = run(["cmd", "/c", REPO / "omp" / "build.bat"], timeout=900)
    if rc != 0 or not (REPO / "omp" / "build" / "omp.exe").exists():
        sys.exit(f"OpenMP build failed:\n{out}")

    log("[3/3] MPI (CMake, Release)")
    cmake = find_cmake()
    if not cmake:
        sys.exit("error: cmake not found (install CMake or Visual Studio with CMake)")
    rc, out = run([cmake, "-S", REPO / "mpi", "-B", REPO / "mpi" / "build"], timeout=900)
    if rc != 0:
        sys.exit(f"MPI cmake configure failed:\n{out}")
    rc, out = run([cmake, "--build", REPO / "mpi" / "build", "--config", "Release"], timeout=900)
    exe = REPO / "mpi" / "build" / "Release" / "hpc-project-mpi.exe"
    if rc != 0 or not exe.exists():
        sys.exit(f"MPI build failed:\n{out}")


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

def run_seq(repeats):
    """Return {image: {"ms": float, "width": int, "height": int}} for seq."""
    log(f"== Running sequential (repeat={repeats}) ==")
    seq_exe = REPO / "sequential" / "build" / "seq.exe"
    tmp = REPO / "results" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    results = {}
    for name in IMAGES:
        src = REPO / "Data" / "Input" / f"{name}.png"
        dst = tmp / f"seq_{name}.png"
        rc, out = run([seq_exe, src, dst, "--repeat", repeats, "--quiet"], timeout=600)
        m = re.search(r"compute_ms=([\d.eE+-]+)", out)
        w = re.search(r"width=(\d+)", out)
        h = re.search(r"height=(\d+)", out)
        if rc != 0 or not m:
            log(f"  !! seq failed on {name}.png (rc={rc})")
            results[name] = None
            continue
        results[name] = {"ms": float(m.group(1)),
                         "width": int(w.group(1)) if w else 0,
                         "height": int(h.group(1)) if h else 0}
        log(f"  {name:14s} compute {results[name]['ms']:.4f} ms")
    return results


def run_omp():
    """Return {image: {"ms": {threads: ms}, "width": int, "height": int}}."""
    log("== Running OpenMP (--no-gui) ==")
    rc, out = run([REPO / "omp" / "build" / "omp.exe", "--no-gui"],
                  cwd=REPO / "omp", timeout=3600)
    if rc != 0:
        log(f"  !! omp exited with code {rc}")

    results = {}
    current = None
    for line in out.splitlines():
        m = re.match(r"Image: (\w+)\.png", line)
        if m:
            current = m.group(1)
            results[current] = {"ms": {}, "width": 0, "height": 0}
            continue
        if current is None:
            continue
        m = re.match(r"Image dimensions: (\d+) x (\d+)", line)
        if m:
            results[current]["width"] = int(m.group(1))
            results[current]["height"] = int(m.group(2))
            continue
        m = re.match(r"Threads: (\d+) \| Time: ([\d.eE+-]+) ms", line)
        if m:
            results[current]["ms"][int(m.group(1))] = float(m.group(2))

    for name in IMAGES:
        r = results.get(name)
        if not r or not r["ms"]:
            log(f"  !! no OpenMP timings parsed for {name}.png")
            results[name] = None
        else:
            best_t = min(r["ms"], key=r["ms"].get)
            log(f"  {name:14s} best {r['ms'][best_t]:.4f} ms @ {best_t} threads")
    return results


def run_mpi(nprocs):
    """Return {image: {"ms": {procs: ms}, "width": int, "height": int}}."""
    mpiexec = find_mpiexec()
    if not mpiexec:
        log("  !! mpiexec not found; skipping MPI")
        return {name: None for name in IMAGES}

    log(f"== Running MPI (mpiexec -n {nprocs}) ==")
    rc, out = run([mpiexec, "-n", nprocs,
                   REPO / "mpi" / "build" / "Release" / "hpc-project-mpi.exe"],
                  cwd=REPO / "mpi", timeout=3600)
    if rc != 0:
        log(f"  !! mpi exited with code {rc}")

    results = {}
    current = None
    for line in out.splitlines():
        m = re.match(r"Image: (\w+)\.png", line)
        if m:
            current = m.group(1)
            results[current] = {"ms": {}, "width": 0, "height": 0}
            continue
        if current is None:
            continue
        m = re.match(r"Image dimensions: (\d+) x (\d+)", line)
        if m:
            results[current]["width"] = int(m.group(1))
            results[current]["height"] = int(m.group(2))
            continue
        m = re.match(r"Processes: (\d+) \| Time: ([\d.eE+-]+) ms", line)
        if m:
            results[current]["ms"][int(m.group(1))] = float(m.group(2))

    for name in IMAGES:
        r = results.get(name)
        if not r or not r["ms"]:
            log(f"  !! no MPI timings parsed for {name}.png")
            results[name] = None
        else:
            best_p = min(r["ms"], key=r["ms"].get)
            log(f"  {name:14s} best {r['ms'][best_p]:.4f} ms @ {best_p} processes")
    return results


def verify_outputs():
    """Check that the sequential equalization is pixel-identical to the
    OpenMP and MPI outputs by comparing with `seq --compare` (exit 0 =
    MATCH, exit 2 = mismatch).

    Returns {image: {"omp": str, "mpi": str}}.
    """
    log("== Verifying identical output (seq vs omp vs mpi) ==")
    seq_exe = REPO / "sequential" / "build" / "seq.exe"
    tmp = REPO / "results" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    results = {}
    for name in IMAGES:
        src = REPO / "Data" / "Input" / f"{name}.png"
        out = tmp / f"verify_{name}.pgm"
        entry = {}
        refs = (("omp", REPO / "Data" / "Output" / f"{name}_equalized.png"),
                ("mpi", REPO / "mpi" / "Data" / "Output" / f"{name}_equalized.png"))
        for label, ref in refs:
            if not ref.exists():
                entry[label] = "n/a"
                continue
            rc, _ = run([seq_exe, src, out, "--quiet", "--compare", ref], timeout=600)
            entry[label] = {0: "MATCH", 2: "MISMATCH"}.get(rc, f"error({rc})")
        results[name] = entry
        log(f"  {name:14s} vs omp: {entry['omp']}, vs mpi: {entry['mpi']}")
    return results


# --------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------

def fmt_ms(t):
    return f"{t:.4f}" if t is not None else "n/a"


def best_of(r):
    """Return (time, config_label) for the fastest configuration."""
    if not r or not r.get("ms"):
        return None, None
    if isinstance(r["ms"], dict) and r["ms"]:
        key = min(r["ms"], key=r["ms"].get)
        return r["ms"][key], str(key)
    return None, None


def write_report(seq, omp, mpi, verify, seq_repeats, mpi_procs, out_path):
    lines = []
    lines.append("# Histogram Equalization Benchmark")
    lines.append("")
    lines.append(f"Generated {date.today().isoformat()} by `scripts/run_all_benchmarks.py` "
                 "on " + socket.gethostname() +
                 f" ({platform.processor().strip() or 'PC'}, {os.cpu_count()} logical cores).")
    lines.append("")
    lines.append("All three versions were built with MSVC at `/O2` "
                 "(OpenMP: `/clr`, MPI: MS-MPI, CMake Release).")
    lines.append("")
    lines.append(f"Times are **compute only** (image I/O excluded), in milliseconds: "
                 f"mean of {seq_repeats} runs (sequential, OpenMP), "
                 f"mean of 200 runs on the slowest process (MPI, which includes "
                 "scatter/gather communication). Same input images for all three "
                 "(`Data/Input/*.png`).")
    lines.append("")

    # --- Table 1: per-image, best configuration -------------------------
    lines.append("## Times per image (best configuration)")
    lines.append("")
    lines.append("| Image | Size | Pixels | Sequential | OpenMP (best) | MPI (best) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for name in IMAGES:
        s, o, m = seq.get(name), omp.get(name), mpi.get(name)
        size = "n/a"
        pixels = None
        for r in (o, m, s):
            if r and r.get("width"):
                size = f"{r['width']}x{r['height']}"
                pixels = r["width"] * r["height"]
                break
        px = f"{pixels:,}" if pixels else "n/a"
        s_ms = s["ms"] if s else None
        o_ms, o_cfg = best_of(o)
        m_ms, m_cfg = best_of(m)
        o_txt = f"{fmt_ms(o_ms)} (@ {o_cfg} thr)" if o_ms is not None else "n/a"
        m_txt = f"{fmt_ms(m_ms)} (@ {m_cfg} proc)" if m_ms is not None else "n/a"
        lines.append(f"| {name} | {size} | {px} | {fmt_ms(s_ms)} | {o_txt} | {m_txt} |")
    lines.append("")

    # --- Table 2: OpenMP scaling ----------------------------------------
    lines.append("## OpenMP scaling (threads)")
    lines.append("")
    lines.append("| Image | " + " | ".join(str(t) for t in OMP_THREADS) + " |")
    lines.append("|---|" + "---:|" * len(OMP_THREADS))
    for name in IMAGES:
        r = omp.get(name)
        cells = []
        for t in OMP_THREADS:
            cells.append(fmt_ms(r["ms"].get(t)) if r and r.get("ms") else "n/a")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")

    # --- Table 3: MPI scaling -------------------------------------------
    lines.append(f"## MPI scaling (processes, launched with -n {mpi_procs})")
    lines.append("")
    lines.append("| Image | " + " | ".join(str(p) for p in MPI_PROCS) + " |")
    lines.append("|---|" + "---:|" * len(MPI_PROCS))
    for name in IMAGES:
        r = mpi.get(name)
        cells = []
        for p in MPI_PROCS:
            cells.append(fmt_ms(r["ms"].get(p)) if r and r.get("ms") else "n/a")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")

    # --- Output identity check -------------------------------------------
    if verify is not None:
        lines.append("## Output identity check (sequential vs OpenMP vs MPI)")
        lines.append("")
        lines.append("All three versions use the same grayscale conversion "
                     "(`(R+G+B)/3`) and LUT formula (`floor(255*cum/N)`), so "
                     "their equalized images must be pixel-identical. Checked "
                     "with `seq --compare` against the PNGs written by the "
                     "OpenMP and MPI runs (MATCH = identical pixels):")
        lines.append("")
        lines.append("| Image | vs OpenMP | vs MPI |")
        lines.append("|---|---|---|")
        for name in IMAGES:
            v = verify.get(name) or {}
            lines.append(f"| {name} | {v.get('omp', 'n/a')} | {v.get('mpi', 'n/a')} |")
        lines.append("")
        lines.append("(JPEG inputs are not covered: the stb and GDI+ decoders "
                     "are not bit-exact, so results may differ by ±1.)")
        lines.append("")

    lines.append("Notes:")
    lines.append("")
    lines.append("- Sequential and OpenMP time the identical compute loop "
                 "(histogram + LUT + remap); MPI additionally times the "
                 "scatter/gather/ reduce communication, so its numbers are an "
                 "upper bound for the same work.")
    lines.append("- Small images are dominated by per-call overhead; the "
                 "largest image (`test`) is where parallelism pays off.")
    lines.append("- Output PNGs are written to `Data/Output/` (OpenMP, MPI) "
                 "and `results/tmp/` (sequential); they are not part of the "
                 "timings.")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"\nReport written to {out_path}")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-build", action="store_true",
                    help="reuse existing binaries instead of rebuilding")
    ap.add_argument("--mpi-procs", type=int, default=min(16, os.cpu_count() or 1),
                    help="number of MPI processes to launch (default: core count, max 16)")
    ap.add_argument("--seq-repeats", type=int, default=20,
                    help="computation repeats for the sequential version (default 20)")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the seq-vs-omp-vs-mpi output identity check")
    ap.add_argument("--out", default=str(REPO / "results" / "benchmark_results.md"),
                    help="output markdown file")
    args = ap.parse_args()

    t0 = time.time()
    if not args.skip_build:
        build_all()
    else:
        log("== Skipping builds (--skip-build) ==")

    seq = run_seq(args.seq_repeats)
    omp = run_omp()
    mpi = run_mpi(args.mpi_procs)
    verify = None if args.no_verify else verify_outputs()

    write_report(seq, omp, mpi, verify, args.seq_repeats, args.mpi_procs,
                 Path(args.out))
    log(f"Total wall time: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()