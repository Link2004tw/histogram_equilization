#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <cstdint>
#include <string>
#include <vector>

namespace io {
using namespace std;
struct Image {
  int width = 0;
  int height = 0;
  vector<uint8_t> gray;
  size_t pixels() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height);
  }
};

Image load_gray(const string& path);
void save_gray(const string& path, const Image& image);
void write_pgm(const string& path, const Image& image);
}

#endif
