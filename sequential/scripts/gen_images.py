"""Generate grayscale test images as PGM files in sequential/data/.

  * albert_<size>.pgm     -- the course photo tiled up to <size> x <size>
  * gradient_1024.pgm     -- horizontal 0..255 ramp (already uses the full range)
  * noise_1024.pgm        -- uniform random noise
  * lowcontrast_1024.pgm  -- random values in 100..155 (equalization helps most)

Only the Python standard library is used.  If the source photo is not
already a PGM file, the built C++ program converts it for us
(``seq <source> <tmp> --dump-gray <tmp.pgm>``), so build first with
build.bat (Windows) or make (Linux/macOS/MinGW).  Use --skip-albert
to generate only the synthetic images.

Usage:
    python scripts/gen_images.py
    python scripts/gen_images.py --sizes 512,1024,2048
    python scripts/gen_images.py --skip-albert
"""
import argparse
import os
import pathlib
import random
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pgm_io import read_pgm, write_pgm

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE = ROOT.parent / "Data" / "Input" / "Albert Einstein.jpg"


def default_exe() -> pathlib.Path:
    name = "seq.exe" if os.name == "nt" else "seq"
    return ROOT / "build" / name


def load_source_gray():
    """Return (width, height, pixels) for the source photo as grayscale."""
    exe = default_exe()
    if not exe.exists():
        raise SystemExit(
            f"converter {exe} was not found -- build first "
            "(build.bat or make), or use --skip-albert"
        )
    dump_path = DATA / "_source_gray.pgm"
    throwaway = DATA / "_source_out.pgm"
    try:
        try:
            subprocess.run(
                [str(exe), str(SOURCE), str(throwaway),
                 "--dump-gray", str(dump_path), "--quiet"],
                check=True, capture_output=True, text=True,
            )
        except subprocess.CalledProcessError as error:
            detail = (error.stderr or error.stdout or "").strip()
            raise SystemExit(
                f"failed to convert {SOURCE} with {exe}" + (f": {detail}" if detail else "")
            ) from None
        return read_pgm(dump_path)
    finally:
        dump_path.unlink(missing_ok=True)
        throwaway.unlink(missing_ok=True)


def tile_to_size(width, height, pixels, size):
    """Repeat the source image until it covers size x size, then crop."""
    reps_x = -(-size // width)
    out = bytearray(size * size)
    for y in range(size):
        src = (y % height) * width
        row = (pixels[src : src + width] * reps_x)[:size]
        out[y * size : (y + 1) * size] = row
    return bytes(out)


def save(width, height, pixels, path: pathlib.Path) -> None:
    write_pgm(path, width, height, pixels)
    print(f"wrote {path.relative_to(ROOT)} ({width}x{height})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="512,1024,2048,4096,8192",
                        help="comma separated square sizes (default: %(default)s)")
    parser.add_argument("--skip-albert", action="store_true",
                        help="only generate the synthetic images")
    args = parser.parse_args()

    try:
        sizes = [int(text) for text in args.sizes.split(",")]
    except ValueError:
        parser.error("--sizes must be a comma separated list of integers")
    if any(size <= 0 for size in sizes):
        parser.error("--sizes values must be positive")

    DATA.mkdir(parents=True, exist_ok=True)

    if not args.skip_albert:
        if not SOURCE.exists():
            raise SystemExit(f"source image not found: {SOURCE}")
        width, height, pixels = load_source_gray()
        for size in sizes:
            save(size, size, tile_to_size(width, height, pixels, size),
                 DATA / f"albert_{size}.pgm")

    size = 1024
    row = bytes((x * 255) // (size - 1) for x in range(size))
    save(size, size, row * size, DATA / "gradient_1024.pgm")

    rng = random.Random(42)
    save(size, size, rng.randbytes(size * size), DATA / "noise_1024.pgm")
    lowcontrast_table = bytes(100 + (value % 56) for value in range(256))
    save(size, size, rng.randbytes(size * size).translate(lowcontrast_table),
         DATA / "lowcontrast_1024.pgm")


if __name__ == "__main__":
    main()
