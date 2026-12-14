// test_seq.cpp -- unit tests for the histogram equalization core.
//
// Runs without any image files: every case is built in memory. Run from the
// build directory (run_tests.bat does that for you).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "histeq_common.h"
#include "image_io.h"

namespace {

int g_failures = 0;

void expect(bool condition, const std::string& name) {
  if (condition) {
    std::printf("PASS  %s\n", name.c_str());
  } else {
    std::printf("FAIL  %s\n", name.c_str());
    ++g_failures;
  }
}

std::vector<uint8_t> equalize(const std::vector<uint8_t>& input, int max_level) {
  const std::vector<uint64_t> hist =
      histeq::build_histogram(input.data(), input.size());
  const std::vector<uint8_t> lut =
      histeq::build_lut(hist, input.size(), max_level);
  std::vector<uint8_t> output(input.size());
  histeq::apply_lut(input.data(), output.data(), input.size(), lut);
  return output;
}

// Deliberately naive reference: O(bins * N) counting plus an O(bins) cumulative
// sum for every pixel. It shares no code with histeq_common, so it catches
// indexing and off-by-one mistakes in the fast implementation.
std::vector<uint8_t> reference_equalize(const std::vector<uint8_t>& input,
                                        int max_level) {
  const std::size_t n = input.size();
  std::vector<uint64_t> counts(histeq::kBins, 0);
  for (int v = 0; v < histeq::kBins; ++v) {
    std::size_t c = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (input[i] == v) {
        ++c;
      }
    }
    counts[static_cast<std::size_t>(v)] = c;
  }

  std::vector<uint8_t> output(n);
  for (std::size_t i = 0; i < n; ++i) {
    uint64_t cum = 0;
    for (int v = 0; v <= input[i]; ++v) {
      cum += counts[static_cast<std::size_t>(v)];
    }
    output[i] = static_cast<uint8_t>(
        (cum * static_cast<uint64_t>(max_level)) / static_cast<uint64_t>(n));
  }
  return output;
}

void test_brief_example() {
  // The brief's 4x4 example: intensities 1..8 scaled to 1..20.
  const std::vector<uint8_t> input = {
      3, 2, 4, 5,  //
      7, 7, 8, 2,  //
      3, 1, 2, 3,  //
      5, 4, 6, 7,  //
  };
  const std::vector<uint8_t> expected = {
      8, 5, 11, 13,   //
      18, 18, 20, 5,  //
      8, 1, 5, 8,     //
      13, 11, 15, 18, //
  };

  const std::vector<uint64_t> hist =
      histeq::build_histogram(input.data(), input.size());
  const std::vector<uint64_t> expected_hist = {0, 1, 3, 3, 2, 2, 1, 3, 1};
  bool hist_ok = true;
  for (int v = 0; v < 9; ++v) {
    hist_ok = hist_ok && hist[static_cast<std::size_t>(v)] ==
                             expected_hist[static_cast<std::size_t>(v)];
  }
  expect(hist_ok, "4x4 example: histogram counts");

  const std::vector<uint8_t> lut =
      histeq::build_lut(hist, input.size(), 20);
  const std::vector<uint8_t> expected_lut = {0, 1, 5, 8, 11, 13, 15, 18, 20};
  bool lut_ok = true;
  for (int v = 0; v < 9; ++v) {
    lut_ok = lut_ok && lut[static_cast<std::size_t>(v)] ==
                           expected_lut[static_cast<std::size_t>(v)];
  }
  expect(lut_ok, "4x4 example: LUT values");

  const std::vector<uint8_t> output = equalize(input, 20);
  expect(output == expected, "4x4 example: output matches the brief exactly");
}

void test_single_pixel() {
  const std::vector<uint8_t> input = {100};
  const std::vector<uint8_t> output = equalize(input, 255);
  expect(output.size() == 1 && output[0] == 255,
         "1x1 image: single pixel maps to max level");
}

void test_constant_images() {
  // Equalization maps a constant image to a constant image at the max level:
  // the cumulative count jumps straight to N at that intensity.
  const std::vector<uint8_t> black(64 * 64, 0);
  const std::vector<uint8_t> black_out = equalize(black, 255);
  bool black_ok = black_out.size() == black.size();
  for (const uint8_t v : black_out) {
    black_ok = black_ok && v == 255;
  }
  expect(black_ok, "all-black image: every pixel becomes the max level");

  const std::vector<uint8_t> constant(64 * 64, 77);
  const std::vector<uint8_t> constant_out = equalize(constant, 255);
  bool constant_ok = constant_out.size() == constant.size();
  for (const uint8_t v : constant_out) {
    constant_ok = constant_ok && v == 255;
  }
  expect(constant_ok, "constant image: every pixel becomes the max level");
}

void test_full_range_ramp() {
  std::vector<uint8_t> input(histeq::kBins);
  for (int v = 0; v < histeq::kBins; ++v) {
    input[static_cast<std::size_t>(v)] = static_cast<uint8_t>(v);
  }
  const std::vector<uint8_t> output = equalize(input, 255);

  bool monotonic = true;
  for (std::size_t i = 1; i < output.size(); ++i) {
    monotonic = monotonic && output[i] >= output[i - 1];
  }
  expect(monotonic, "full-range ramp: output is non-decreasing");
  expect(output.front() == 0, "full-range ramp: darkest pixel stays 0");
  expect(output.back() == 255, "full-range ramp: brightest pixel stays 255");
}

void test_random_against_reference() {
  std::mt19937 generator(12345);
  std::uniform_int_distribution<int> distribution(0, 255);
  std::vector<uint8_t> input(512 * 512);
  for (uint8_t& pixel : input) {
    pixel = static_cast<uint8_t>(distribution(generator));
  }

  const std::vector<uint8_t> fast = equalize(input, 255);
  const std::vector<uint8_t> reference = reference_equalize(input, 255);

  int max_diff = 0;
  const bool equal = histeq::compare(fast.data(), reference.data(), fast.size(),
                                     max_diff);
  expect(equal, "512x512 random image: identical to the naive reference");
  if (!equal) {
    std::printf("      max difference: %d\n", max_diff);
  }

  // Different max level must scale the same way.
  const std::vector<uint8_t> fast20 = equalize(input, 20);
  const std::vector<uint8_t> reference20 = reference_equalize(input, 20);
  int max_diff20 = 0;
  expect(histeq::compare(fast20.data(), reference20.data(), fast20.size(),
                         max_diff20),
         "512x512 random image: max level 20 matches the reference");
}

void test_pgm_round_trip() {
  const std::vector<uint8_t> pixels = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  io::Image image;
  image.width = 3;
  image.height = 3;
  image.gray = pixels;

  const std::string path = "test_roundtrip.pgm";
  io::write_pgm(path, image);
  const io::Image loaded = io::load_gray(path);
  std::remove(path.c_str());

  expect(loaded.width == 3 && loaded.height == 3, "PGM round trip: dimensions");
  int max_diff = 0;
  expect(histeq::compare(loaded.gray.data(), pixels.data(), pixels.size(),
                         max_diff),
         "PGM round trip: pixel data is preserved");
}

}  // namespace

int main() {
  test_brief_example();
  test_single_pixel();
  test_constant_images();
  test_full_range_ramp();
  test_random_against_reference();
  test_pgm_round_trip();

  if (g_failures == 0) {
    std::printf("\nAll tests passed.\n");
    return 0;
  }
  std::printf("\n%d test(s) failed.\n", g_failures);
  return 1;
}
