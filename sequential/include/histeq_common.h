#ifndef HISTEQ_COMMON_H
#define HISTEQ_COMMON_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace histeq {
using namespace std;
constexpr int kBins = 256;
vector<uint64_t> build_histogram(const uint8_t* pixels, size_t n);
vector<uint8_t> build_lut(const vector<uint64_t>& hist,
                               size_t n, int max_level);
void apply_lut(const uint8_t* in, uint8_t* out, size_t n,
               const vector<uint8_t>& lut);
uint64_t checksum(const uint8_t* pixels, size_t n);
bool compare(const uint8_t* a, const uint8_t* b, size_t n, int& max_diff);
}

#endif
