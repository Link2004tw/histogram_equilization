#include "histeq_common.h"

#include <algorithm>
#include <cassert>

namespace histeq {

std::vector<uint64_t> build_histogram(const uint8_t* pixels, std::size_t n) {
  std::vector<uint64_t> hist(kBins, 0);
  for (std::size_t i = 0; i < n; ++i) {
    ++hist[pixels[i]];
  }
  return hist;
}

std::vector<uint8_t> build_lut(const std::vector<uint64_t>& hist,
                               std::size_t n, int max_level) {
  assert(hist.size() == static_cast<std::size_t>(kBins));
  assert(max_level >= 0 && max_level <= 255);

  std::vector<uint8_t> lut(kBins, 0);
  if (n == 0) {
    return lut;
  }

  const uint64_t max_level_u = static_cast<uint64_t>(max_level);
  uint64_t cum = 0;
  for (int v = 0; v < kBins; ++v) {
    cum += hist[static_cast<std::size_t>(v)];
    // Integer division is the floor required by the algorithm. cum is at most
    // n, so cum * max_level fits comfortably in 64 bits for any real image.
    lut[static_cast<std::size_t>(v)] =
        static_cast<uint8_t>((cum * max_level_u) / n);
  }
  return lut;
}

void apply_lut(const uint8_t* in, uint8_t* out, std::size_t n,
               const std::vector<uint8_t>& lut) {
  assert(lut.size() == static_cast<std::size_t>(kBins));
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = lut[in[i]];
  }
}

uint64_t checksum(const uint8_t* pixels, std::size_t n) {
  // FNV-1a, 64-bit.
  uint64_t hash = 1469598103934665603ULL;
  for (std::size_t i = 0; i < n; ++i) {
    hash ^= static_cast<uint64_t>(pixels[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

bool compare(const uint8_t* a, const uint8_t* b, std::size_t n, int& max_diff) {
  max_diff = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const int diff = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    if (diff > max_diff) {
      max_diff = diff;
    }
  }
  return max_diff == 0;
}

}  // namespace histeq
