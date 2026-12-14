// histeq_common.h -- histogram equalization core, shared by every version
// (sequential, OpenMP, MPI).
//
// The algorithm is deliberately split into three stages so that a parallel
// implementation only has to replace the loops, never the arithmetic:
//
//   1. build_histogram : hist[v] = number of pixels with intensity v
//   2. build_lut       : lut[v] = floor(cum[v] * max_level / N)
//   3. apply_lut       : out[i] = lut[in[i]]
//
// Everything uses integer cumulative counts (64-bit) instead of floating point
// probabilities. That makes the floor step exact and guarantees that all
// versions produce byte-for-byte identical output.
#ifndef HISTEQ_COMMON_H
#define HISTEQ_COMMON_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace histeq {

// Number of histogram bins. Input images are 8-bit grayscale, so intensity
// values are in [0, 255].
constexpr int kBins = 256;

// Count how many pixels have each intensity. Returns kBins counters.
std::vector<uint64_t> build_histogram(const uint8_t* pixels, std::size_t n);

// Build the lookup table from a histogram.
//
//   cum[v] = hist[0] + ... + hist[v]
//   lut[v] = (cum[v] * max_level) / n      (integer division == floor)
//
// `n` is the total number of pixels the histogram was built from and
// `max_level` is the highest output intensity (255 for a normal 8-bit image,
// 20 for the brief's worked example). Returns kBins entries; each entry is
// <= max_level so it fits in a uint8_t.
std::vector<uint8_t> build_lut(const std::vector<uint64_t>& hist,
                               std::size_t n, int max_level);

// Remap every pixel through the lookup table: out[i] = lut[in[i]].
// `in` and `out` may not alias; `lut` must have kBins entries.
void apply_lut(const uint8_t* in, uint8_t* out, std::size_t n,
               const std::vector<uint8_t>& lut);

// FNV-1a 64-bit checksum of a pixel buffer. Used to prove that the parallel
// versions produce exactly the same bytes as the sequential one.
uint64_t checksum(const uint8_t* pixels, std::size_t n);

// Compare two equally sized pixel buffers. Returns true when they are equal;
// otherwise `max_diff` receives the largest absolute difference found.
bool compare(const uint8_t* a, const uint8_t* b, std::size_t n, int& max_diff);

}  // namespace histeq

#endif  // HISTEQ_COMMON_H
