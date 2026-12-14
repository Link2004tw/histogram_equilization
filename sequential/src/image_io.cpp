#include "image_io.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace io {
namespace {

std::string lowercase_extension(const std::string& path) {
  const std::size_t dot = path.find_last_of('.');
  if (dot == std::string::npos) {
    return std::string();
  }
  std::string ext = path.substr(dot);
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext;
}

// Convert one pixel of an interleaved buffer to grayscale.
uint8_t to_gray(const unsigned char* px, int channels) {
  if (channels == 1) {
    return px[0];
  }
  if (channels == 2) {  // gray + alpha: keep the gray channel
    return px[0];
  }
  // Integer luma, identical for every version of the project.
  const unsigned int r = px[0];
  const unsigned int g = px[1];
  const unsigned int b = px[2];
  return static_cast<uint8_t>((77u * r + 150u * g + 29u * b) >> 8);
}

// Minimal binary PGM (P5) reader: stb_image does not handle PNM files.
Image load_pgm(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open PGM file: " + path);
  }

  auto read_token = [&in]() -> std::string {
    std::string token;
    int c = in.get();
    // Skip whitespace and '#' comments.
    while (c != EOF) {
      if (std::isspace(c)) {
        c = in.get();
      } else if (c == '#') {
        while (c != EOF && c != '\n') {
          c = in.get();
        }
      } else {
        break;
      }
    }
    while (c != EOF && !std::isspace(c)) {
      token.push_back(static_cast<char>(c));
      c = in.get();
    }
    return token;
  };

  const std::string magic = read_token();
  if (magic != "P5") {
    throw std::runtime_error("unsupported PGM variant (expected P5): " + path);
  }
  const std::string width_token = read_token();
  const std::string height_token = read_token();
  const std::string maxval_token = read_token();
  if (width_token.empty() || height_token.empty() || maxval_token.empty()) {
    throw std::runtime_error("truncated PGM header: " + path);
  }
  if (maxval_token != "255") {
    throw std::runtime_error("only 8-bit PGM files (maxval 255) are supported: " +
                             path);
  }

  Image image;
  image.width = std::stoi(width_token);
  image.height = std::stoi(height_token);
  if (image.width <= 0 || image.height <= 0) {
    throw std::runtime_error("invalid PGM dimensions: " + path);
  }
  image.gray.resize(image.pixels());
  in.read(reinterpret_cast<char*>(image.gray.data()),
          static_cast<std::streamsize>(image.gray.size()));
  if (in.gcount() != static_cast<std::streamsize>(image.gray.size())) {
    throw std::runtime_error("truncated PGM pixel data: " + path);
  }
  return image;
}

}  // namespace

Image load_gray(const std::string& path) {
  if (lowercase_extension(path) == ".pgm") {
    return load_pgm(path);
  }

  int width = 0;
  int height = 0;
  int channels = 0;
  // Ask stb for the native channel count; we do the grayscale conversion
  // ourselves so the formula is explicit and shared by every version.
  unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, 0);
  if (data == nullptr) {
    const char* reason = stbi_failure_reason();
    throw std::runtime_error("cannot load image '" + path + "': " +
                             (reason != nullptr ? reason : "unknown error"));
  }
  if (width <= 0 || height <= 0) {
    stbi_image_free(data);
    throw std::runtime_error("image has invalid dimensions: " + path);
  }

  Image image;
  image.width = width;
  image.height = height;
  image.gray.resize(image.pixels());

  if (channels == 1) {
    std::copy(data, data + image.pixels(), image.gray.begin());
  } else {
    const std::size_t count = image.pixels();
    for (std::size_t i = 0; i < count; ++i) {
      image.gray[i] = to_gray(data + i * static_cast<std::size_t>(channels), channels);
    }
  }
  stbi_image_free(data);
  return image;
}

void write_pgm(const std::string& path, const Image& image) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("cannot open file for writing: " + path);
  }
  out << "P5\n" << image.width << ' ' << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.gray.data()),
            static_cast<std::streamsize>(image.gray.size()));
  if (!out) {
    throw std::runtime_error("failed while writing PGM file: " + path);
  }
}

void save_gray(const std::string& path, const Image& image) {
  if (image.width <= 0 || image.height <= 0) {
    throw std::runtime_error("refusing to save an empty image: " + path);
  }
  const std::string ext = lowercase_extension(path);
  if (ext == ".pgm" || ext.empty()) {
    write_pgm(path, image);
    return;
  }
  if (ext == ".png") {
    const int ok = stbi_write_png(path.c_str(), image.width, image.height, 1,
                                  image.gray.data(), image.width);
    if (ok == 0) {
      throw std::runtime_error("cannot write PNG file: " + path);
    }
    return;
  }
  throw std::runtime_error(
      "unsupported output extension '" + ext + "' (use .png or .pgm): " + path);
}

}  // namespace io
