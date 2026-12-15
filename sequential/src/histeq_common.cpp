#include "histeq_common.h"

using namespace std;

namespace histeq {
vector<uint64_t> build_histogram(const uint8_t* pixels, size_t n) {
  vector<uint64_t> hist(kBins, 0);
  for (size_t i = 0; i < n; ++i) {
    ++hist[pixels[i]];
  }

  return hist;
}

vector<uint8_t> build_lut(const vector<uint64_t>& hist,
                               size_t n, int max_level) {
  vector<uint8_t> lut(kBins, 0);
  if (n == 0) {
    return lut;
  }

  const uint64_t max_level_u = static_cast<uint64_t>(max_level);
  uint64_t cum = 0;
  for (int v = 0; v < kBins; ++v) {
    cum += hist[static_cast<size_t>(v)];
    lut[static_cast<size_t>(v)] =
        static_cast<uint8_t>((cum * max_level_u) / n);
  }

  return lut;
}

void apply_lut(const uint8_t* in, uint8_t* out, size_t n,
               const vector<uint8_t>& lut) {
  for (size_t i = 0; i < n; ++i) {
    out[i] = lut[in[i]];
  }
}

uint64_t checksum(const uint8_t* pixels, size_t n) {
  uint64_t hash = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) {
    hash ^= static_cast<uint64_t>(pixels[i]);
    hash *= 1099511628211ULL;
  }

  return hash;
}

bool compare(const uint8_t* a, const uint8_t* b, size_t n, int& max_diff) {
  max_diff = 0;
  for (size_t i = 0; i < n; ++i) {
    const int delta = static_cast<int>(a[i]) - static_cast<int>(b[i]);
    const int diff = delta > 0 ? delta : -delta;
    if (diff > max_diff) {
      max_diff = diff;
    }
  }

  return max_diff == 0;
}
}
