# Histogram Equalization — HPC Project

Grayscale histogram equalization implemented three ways and benchmarked on the
same machine and the same image set:

| Version | Folder | Parallelism | Build |
|---|---|---|---|
| Sequential | `sequential/` | — | `sequential\build.bat` (MSVC `/O2`) |
| OpenMP | `omp/` | shared-memory threads | `omp\build.bat` (`cl /clr /O2`, C++/CLI) |
| MPI | `mpi/` | distributed processes | CMake + MS-MPI (Release) |

All three read the images in `Data/Input/` (the MPI version keeps an identical
copy in `mpi/Data/Input/`), convert to 8-bit grayscale, equalize the histogram
and write `*_original.png` / `*_equalized.png` to `Data/Output/`.

See each folder's README / source for algorithm details:

- `sequential/README.md` — algorithm, worked example, unit tests, bench scripts
- `mpi/README.md` — scatter/gather design and measured speedups

## Benchmark

`scripts/run_all_benchmarks.py` builds all three versions, runs them on the
six shared images (`moon`, `clock_motion`, `camera`, `coins`, `page`, `test`),
parses their own timing output and writes the results table:

```bat
scripts\run_all_benchmarks.bat
```

or, with options:

```bat
python scripts\run_all_benchmarks.py --skip-build --mpi-procs 16 --seq-repeats 20
```

The report lands in `results/benchmark_results.md`:

- **Times per image (best configuration)** — sequential vs OpenMP vs MPI
- **OpenMP scaling** — 1/2/4/8/16 threads per image
- **MPI scaling** — 1/2/4/8/16 processes per image
- **Output identity check** — all three versions use the same grayscale
  conversion (`(R+G+B)/3`) and LUT formula, so their equalized images are
  compared pixel-by-pixel (`seq --compare`); use `--no-verify` to skip

All times are compute-only (image I/O excluded): mean of 20 runs for the
sequential and OpenMP versions, mean of 200 runs on the slowest process for
MPI (which additionally includes scatter/gather communication).

Requirements: Visual Studio with the C++ workload (MSVC), Microsoft MPI,
Python 3 (standard library only). The OpenMP version is a C++/CLI app; pass
`--no-gui` to `omp\build\omp.exe` to run it headless (the benchmark script
does this automatically). Without the flag it also opens a WinForms window
showing original vs equalized images.