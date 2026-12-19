#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include "histeq_common.h"

#ifdef __cplusplus

#include <cstdint>
#include <vector>

namespace io {

struct Image {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> gray;

  size_t pixels() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height);
  }
};

/* C++ API (used by the .cpp implementation and tests) */
Image load_gray(const char* path);
void write_pgm(const char* path, const Image& image);
void save_gray(const char* path, const Image& image);

} // namespace io

extern "C" {
#endif

int image_io_load_gray(const char* path, histeq_image_t* out_image);
int image_io_save_gray(const char* path, const histeq_image_t* image);
int image_io_write_pgm(const char* path, const histeq_image_t* image);

#ifdef __cplusplus
}
#endif

#endif