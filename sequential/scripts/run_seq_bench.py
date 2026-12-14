"""Benchmark the sequential implementation over the generated test images.

Each image is run once as a warm-up and then --repeat times (timed inside the
program, compute only). Results are appended to a CSV by the program itself
and summarised in the terminal.

Usage:
    python scripts/run_seq_bench.py
    python scripts/run_seq_bench.py --repeat 10 --pattern "albert_*.png"
"""
import argparse
import datetime
import os
import pathlib
import platform
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULT_RE = re.compile(r"^RESULT,(?P<body>.+)$", re.MULTILINE)


def parse_result(stdout: str) -> dict:
    match = RESULT_RE.search(stdout)
    if match is None:
        raise RuntimeError(f"no RESULT line in program output:\n{stdout}")
    fields = {}
    for part in match.group("body").split(","):
        key, _, value = part.partition("=")
        fields[key] = value
    return fields


def machine_info() -> str:
    cpu = "unknown"
    try:
        cpu = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True, text=True, check=True,
        ).stdout.strip() or cpu
    except Exception:  # best effort only
        pass
    return (
        f"timestamp : {datetime.datetime.now().isoformat(timespec='seconds')}\n"
        f"platform  : {platform.platform()}\n"
        f"cpu       : {cpu}\n"
        f"cores     : {os.cpu_count()}\n"
        f"python    : {platform.python_version()}\n"
        f"compiler  : see build.bat (MSVC /O2 /std:c++17) or Makefile (g++ -O2)\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", default=str(ROOT / "build" / "seq.exe"))
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--csv", default=str(ROOT / "results" / "seq_timings.csv"))
    parser.add_argument("--pattern", default="*.png")
    parser.add_argument("--max-level", type=int, default=255)
    args = parser.parse_args()

    exe = pathlib.Path(args.exe)
    if not exe.exists():
        print(f"error: {exe} not found -- run build.bat first")
        return 1

    images = sorted(pathlib.Path(args.data).glob(args.pattern))
    if not images:
        print(f"error: no images matching {args.pattern} in {args.data}")
        print("hint: run scripts/gen_images.py first")
        return 1

    results_dir = pathlib.Path(ROOT / "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "machine_info.txt").write_text(machine_info(), encoding="utf-8")

    output = results_dir / "bench_out.png"
    rows = []
    for image in images:
        command = [
            str(exe), str(image), str(output),
            "--max-level", str(args.max_level),
            "--repeat", str(args.repeat),
            "--quiet", "--csv", args.csv,
        ]
        # Warm-up run: brings the file into the OS cache and excludes the
        # first-touch page faults from the measured runs.
        warmup = [
            str(exe), str(image), str(output),
            "--max-level", str(args.max_level),
            "--repeat", "1", "--quiet",
        ]
        subprocess.run(warmup, check=True, capture_output=True, text=True)
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        fields = parse_result(completed.stdout)
        rows.append((image.name, fields))
        print(f"{image.name:24s} {fields['width']:>5s}x{fields['height']:<5s} "
              f"{int(fields['pixels']):>10,d} px  "
              f"compute {float(fields['compute_ms']):8.3f} ms  "
              f"total {float(fields['total_ms']):8.3f} ms")

    print(f"\nCSV: {args.csv}")
    print(f"machine info: {results_dir / 'machine_info.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
