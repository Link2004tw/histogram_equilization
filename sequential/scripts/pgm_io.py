"""Tiny binary PGM (P5) helpers using only the Python standard library.

The C++ program uses the vendored stb headers for PNG/JPEG, but the
standard library has no image codecs.  These helpers therefore support
only 8-bit PGM, which ``seq --dump-gray`` can always produce.
"""
from collections import Counter
from pathlib import Path

_WHITESPACE = b" \t\r\n"


def read_pgm(path):
    """Return ``(width, height, pixels)`` for an 8-bit binary PGM file."""
    data = Path(path).read_bytes()
    pos = 0
    tokens = []

    while len(tokens) < 4:
        while pos < len(data):
            byte = data[pos]
            if byte in _WHITESPACE:
                pos += 1
            elif byte == 35:
                while pos < len(data) and data[pos] != 10:
                    pos += 1
            else:
                break
        if pos >= len(data):
            raise ValueError(f"truncated PGM header: {path}")

        start = pos
        while pos < len(data) and data[pos] not in _WHITESPACE:
            pos += 1
        tokens.append(data[start:pos].decode("ascii"))

    if pos < len(data) and data[pos] in _WHITESPACE:
        pos += 1
        if data[pos - 1] == 13 and pos < len(data) and data[pos] == 10:
            pos += 1

    magic, width_text, height_text, maxval_text = tokens
    if magic != "P5":
        raise ValueError(f"unsupported PGM variant (expected P5): {path}")
    if maxval_text != "255":
        raise ValueError(f"only 8-bit PGM files (maxval 255) are supported: {path}")

    try:
        width = int(width_text)
        height = int(height_text)
    except ValueError:
        raise ValueError(f"invalid PGM dimensions: {path}") from None
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid PGM dimensions: {path}")

    pixels = data[pos : pos + width * height]
    if len(pixels) != width * height:
        raise ValueError(f"truncated PGM pixel data: {path}")
    return width, height, pixels


def write_pgm(path, width, height, pixels):
    """Write an 8-bit binary PGM file, creating parent directories."""
    if len(pixels) != width * height:
        raise ValueError("pixel count does not match width * height")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + bytes(pixels))


def histogram(pixels):
    """Return the 256-bin histogram of a bytes-like pixel buffer."""
    counts = [0] * 256
    for value, count in Counter(pixels).items():
        counts[value] = count
    return counts
