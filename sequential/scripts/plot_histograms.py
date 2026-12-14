"""Plot before/after histograms for the report.

Usage:
    python scripts/plot_histograms.py results/albert_gray.pgm results/albert_out.png --name albert
"""
import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]


def pixel_stats(path: pathlib.Path):
    array = np.asarray(Image.open(path).convert("L"))
    counts = np.bincount(array.ravel(), minlength=256)
    return array, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="grayscale input image (or --dump-gray output)")
    parser.add_argument("output", help="equalized output image")
    parser.add_argument("--name", default=None, help="plot file name (default: output stem)")
    parser.add_argument("--outdir", default=str(ROOT / "results"))
    args = parser.parse_args()

    input_path = pathlib.Path(args.input)
    output_path = pathlib.Path(args.output)
    gray_in, before = pixel_stats(input_path)
    gray_out, after = pixel_stats(output_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for axis, data, gray, title, path in (
        (axes[0], before, gray_in, "before (input)", input_path),
        (axes[1], after, gray_out, "after (equalized)", output_path),
    ):
        axis.bar(np.arange(256), data, width=1.0, color="#4c72b0")
        axis.set_title(f"{title}\n{path.name}")
        axis.set_xlim(0, 255)
        axis.set_xlabel("intensity")
        axis.set_ylabel("pixels")
        axis.text(
            0.02,
            0.95,
            f"{np.count_nonzero(data)} intensity levels used\n"
            f"range {int(gray.min())}..{int(gray.max())}\n"
            f"pixel std {gray.std():.1f}",
            transform=axis.transAxes,
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )
    fig.suptitle("Histogram equalization: before vs after")
    fig.tight_layout()

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = args.name or output_path.stem
    destination = outdir / f"hist_{name}.png"
    fig.savefig(destination, dpi=120)
    print(f"wrote {destination}")

    for label, gray, counts in (("input", gray_in, before), ("output", gray_out, after)):
        print(
            f"{label:6s}: {np.count_nonzero(counts):3d} levels, "
            f"range {int(gray.min())}..{int(gray.max())}, "
            f"mean {gray.mean():.1f}, std {gray.std():.1f}"
        )


if __name__ == "__main__":
    main()
