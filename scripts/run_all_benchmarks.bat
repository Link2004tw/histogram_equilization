@echo off
rem Build and benchmark sequential / OpenMP / MPI, write results\benchmark_results.md
cd /d "%~dp0.."
python scripts\run_all_benchmarks.py %*