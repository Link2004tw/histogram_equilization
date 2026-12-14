"""Independent numpy reference for histogram equalization.

Reads the grayscale image exactly as the C++ program saw it (use
`seq ... --dump-gray gray.pgm`) and checks the equalized output pixel by pixel.

Usage:
    python scripts/verify_reference.py results/albert_gray.pgm results/albert_out.png
"""
import argparse
import pathlib

import numpy as np
from PIL import Image


def equalize(gray: np.ndarray, max_level: int) -> np.ndarray:
    flat = gray.ravel().astype(np.int64)
    hist = np.bincount(flat, minlength=256)
    cum = np.cumsum(hist)
    lut = (cum * max_level) // flat.size
    lut = np.minimum(lut, 255).astype(np.uint8)
    return lut[gray]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gray", help="8-bit grayscale input (PGM/PNG)")
    parser.add_argument("output", help="equalized output produced by the C++ program")
    parser.add_argument("--max-level", type=int, default=255)
    args = parser.parse_args()

    gray = np.asarray(Image.open(args.gray).convert("L"))
    output = np.asarray(Image.open(args.output).convert("L"))
    if gray.shape != output.shape:
        print(f"FAIL: shape mismatch {gray.shape} vs {output.shape}")
        return 1

    reference = equalize(gray, args.max_level)
    diff = np.abs(output.astype(np.int16) - reference.astype(np.int16))
    mismatches = int(np.count_nonzero(diff))
    print(f"image      : {pathlib.Path(args.gray).name} {gray.shape[1]}x{gray.shape[0]}")
    print(f"max level  : {args.max_level}")
    print(f"mismatches : {mismatches} / {gray.size}")
    print(f"max diff   : {int(diff.max())}")
    if mismatches == 0:
        print("MATCH: the C++ output equals the numpy reference exactly.")
        return 0
    print("MISMATCH: the C++ output differs from the numpy reference.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
