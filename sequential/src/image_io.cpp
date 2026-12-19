#include "image_io.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <cctype>

namespace io {

namespace {

const char* get_extension(const char* path) {
  const char* dot = std::strrchr(path, '.');
  return dot ? dot : "";
}

bool extension_equals(const char* path, const char* ext) {
  const char* path_ext = get_extension(path);
  while (*path_ext && *ext) {
    char pc = *path_ext;
    char ec = *ext;
    if (pc >= 'A' && pc <= 'Z') pc = pc - 'A' + 'a';
    if (ec >= 'A' && ec <= 'Z') ec = ec - 'A' + 'a';
    if (pc != ec) return false;
    ++path_ext;
    ++ext;
  }
  return *path_ext == *ext;
}

bool is_space(int c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

int read_token(std::ifstream& in, char* buffer, size_t buffer_size) {
  int c = in.get();
  while (c >= 0) {
    if (is_space(c)) {
      c = in.get();
    } else if (c == '#') {
      while (c >= 0 && c != '\n') {
        c = in.get();
      }
    } else {
      break;
    }
  }

  size_t i = 0;
  while (c >= 0 && !is_space(c) && i + 1 < buffer_size) {
    buffer[i++] = static_cast<char>(c);
    c = in.get();
  }
  buffer[i] = '\0';
  return static_cast<int>(i);
}

Image load_pgm(const char* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error(std::string("cannot open PGM file: ") + path);
  }

  char token[256];
  read_token(in, token, sizeof(token));
  if (std::strcmp(token, "P5") != 0) {
    throw std::runtime_error(std::string("unsupported PGM variant (expected P5): ") + path);
  }

  char width_token[256], height_token[256], maxval_token[256];
  read_token(in, width_token, sizeof(width_token));
  read_token(in, height_token, sizeof(height_token));
  read_token(in, maxval_token, sizeof(maxval_token));

  if (width_token[0] == '\0' || height_token[0] == '\0' || maxval_token[0] == '\0') {
    throw std::runtime_error(std::string("truncated PGM header: ") + path);
  }

  if (std::strcmp(maxval_token, "255") != 0) {
    throw std::runtime_error(std::string("only 8-bit PGM files (maxval 255) are supported: ") + path);
  }

  Image image;
  image.width = std::atoi(width_token);
  image.height = std::atoi(height_token);
  if (image.width <= 0 || image.height <= 0) {
    throw std::runtime_error(std::string("invalid PGM dimensions: ") + path);
  }

  image.gray.resize(image.pixels());
  in.read(reinterpret_cast<char*>(image.gray.data()),
          static_cast<std::streamsize>(image.gray.size()));
  if (in.gcount() != static_cast<std::streamsize>(image.gray.size())) {
    throw std::runtime_error(std::string("truncated PGM pixel data: ") + path);
  }

  return image;
}

} // namespace

Image load_gray(const char* path) {
  if (extension_equals(path, ".pgm")) {
    return load_pgm(path);
  }

  int width = 0;
  int height = 0;
  int channels = 0;
  /* Load RGB and convert with (R+G+B)/3, the same formula the OpenMP and
   * MPI versions use, so all three produce identical output. (stb's
   * 1-channel load would apply a different luma formula instead.) */
  unsigned char* data = stbi_load(path, &width, &height, &channels, 3);
  if (data == nullptr) {
    const char* reason = stbi_failure_reason();
    throw std::runtime_error(std::string("cannot load image '") + path + "': " +
                             (reason != nullptr ? reason : "unknown error"));
  }

  if (width <= 0 || height <= 0) {
    stbi_image_free(data);
    throw std::runtime_error(std::string("image has invalid dimensions: ") + path);
  }

  Image image;
  image.width = width;
  image.height = height;
  image.gray.resize(image.pixels());
  for (size_t i = 0; i < image.pixels(); ++i) {
    image.gray[i] = (uint8_t)
        ((data[3 * i] + data[3 * i + 1] + data[3 * i + 2]) / 3);
  }

  stbi_image_free(data);
  return image;
}

void write_pgm(const char* path, const Image& image) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error(std::string("cannot open file for writing: ") + path);
  }

  out << "P5\n" << image.width << ' ' << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.gray.data()),
            static_cast<std::streamsize>(image.gray.size()));
  if (!out) {
    throw std::runtime_error(std::string("failed while writing PGM file: ") + path);
  }
}

void save_gray(const char* path, const Image& image) {
  if (image.width <= 0 || image.height <= 0) {
    throw std::runtime_error(std::string("refusing to save an empty image: ") + path);
  }

  if (extension_equals(path, ".pgm") || std::strcmp(get_extension(path), "") == 0) {
    write_pgm(path, image);
    return;
  }

  if (extension_equals(path, ".png")) {
    const int ok = stbi_write_png(path, image.width, image.height, 1,
                                  image.gray.data(), image.width);
    if (ok == 0) {
      throw std::runtime_error(std::string("cannot write PNG file: ") + path);
    }
    return;
  }

  throw std::runtime_error(
      std::string("unsupported output extension '") + get_extension(path) + "' (use .png or .pgm): " + path);
}

} // namespace io
