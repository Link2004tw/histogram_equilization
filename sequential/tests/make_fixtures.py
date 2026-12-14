"""Generate the 4x4 brief-example fixtures as binary PGM files.

Input matrix and expected output are taken from the assignment brief
(intensities 1-8 scaled to the output range 1-20).
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

INPUT = [
    3, 2, 4, 5,
    7, 7, 8, 2,
    3, 1, 2, 3,
    5, 4, 6, 7,
]
EXPECTED = [
    8, 5, 11, 13,
    18, 18, 20, 5,
    8, 1, 5, 8,
    13, 11, 15, 18,
]


def write_pgm(path: pathlib.Path, pixels, width=4, height=4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + bytes(pixels))
    print(f"wrote {path} ({width}x{height})")


if __name__ == "__main__":
    write_pgm(ROOT / "tests" / "data" / "4x4_in.pgm", INPUT)
    write_pgm(ROOT / "tests" / "expected" / "4x4.expected.pgm", EXPECTED)
