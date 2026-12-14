// image_io.h -- grayscale image loading and saving.
//
// Reading is done with stb_image (PNG, JPEG, BMP, TGA, ...) and PGM (P5).
// Writing supports PNG (8-bit grayscale) and PGM (P5). PGM is handy for
// byte-for-byte comparisons between the sequential and parallel versions.
#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <cstdint>
#include <string>
#include <vector>

namespace io {

// A single-channel 8-bit image stored row-major (top row first).
struct Image {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> gray;

  std::size_t pixels() const {
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  }
};

// Load any image stb_image understands, convert it to 8-bit grayscale.
// Throws std::runtime_error on failure.
//
// Conversion (applied identically by every version of the project):
//   gray = (77 * R + 150 * G + 29 * B) >> 8
// i.e. the usual integer luma approximation of 0.299R + 0.587G + 0.114B.
Image load_gray(const std::string& path);

// Save an 8-bit grayscale image. The format is chosen from the extension:
//   .png -> PNG,  .pgm -> binary PGM (P5),  anything else -> .pgm is used.
void save_gray(const std::string& path, const Image& image);

// Write a raw 8-bit grayscale PGM (P5) file. Used by the tests and by
// save_gray() for the .pgm extension.
void write_pgm(const std::string& path, const Image& image);

}  // namespace io

#endif  // IMAGE_IO_H
