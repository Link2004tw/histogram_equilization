"""Generate grayscale test images in sequential/data/.

  * albert_<size>.png  -- the course photo tiled up to <size> x <size>
  * gradient_1024.png  -- horizontal 0..255 ramp (already uses the full range)
  * noise_1024.png     -- uniform random noise
  * lowcontrast_1024.png -- random values in 100..155 (equalization helps most)

Usage:
    python scripts/gen_images.py
    python scripts/gen_images.py --sizes 512,1024,2048
"""
import argparse
import pathlib

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE = ROOT.parent / "Data" / "Input" / "Albert Einstein.jpg"


def tile_to(array: np.ndarray, size: int) -> np.ndarray:
    """Repeat the source image until it covers size x size, then crop."""
    reps_y = -(-size // array.shape[0])  # ceil division
    reps_x = -(-size // array.shape[1])
    return np.tile(array, (reps_y, reps_x))[:size, :size]


def save(array: np.ndarray, path: pathlib.Path) -> None:
    Image.fromarray(array.astype(np.uint8)).save(path)
    print(f"wrote {path.relative_to(ROOT)} ({array.shape[1]}x{array.shape[0]})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="512,1024,2048,4096,8192",
                        help="comma separated square sizes (default: %(default)s)")
    args = parser.parse_args()

    if not SOURCE.exists():
        raise SystemExit(f"source image not found: {SOURCE}")

    DATA.mkdir(parents=True, exist_ok=True)
    source = np.asarray(Image.open(SOURCE).convert("L"))

    for text in args.sizes.split(","):
        size = int(text)
        save(tile_to(source, size), DATA / f"albert_{size}.png")

    size = 1024
    ramp = np.linspace(0, 255, size, dtype=np.uint8)
    save(np.tile(ramp, (size, 1)), DATA / "gradient_1024.png")

    rng = np.random.default_rng(42)
    save(rng.integers(0, 256, (size, size)), DATA / "noise_1024.png")
    save(rng.integers(100, 156, (size, size)), DATA / "lowcontrast_1024.png")


if __name__ == "__main__":
    main()
