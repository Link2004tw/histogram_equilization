#include "image_io.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <fstream>
#include <stdexcept>

using namespace std;

namespace io {

namespace {
string lowercase_extension(const string& path) {
  const size_t dot = path.find_last_of('.');
  if (dot == string::npos) {
    return string();
  }

  string ext = path.substr(dot);
  for (char& c : ext) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }

  return ext;
}

bool is_space(int c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

Image load_pgm(const string& path) {
  ifstream in(path, ios::binary);
  if (!in) {
    throw runtime_error("cannot open PGM file: " + path);
  }

  auto read_token = [&in]() -> string {
    string token;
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

    while (c >= 0 && !is_space(c)) {
      token.push_back(static_cast<char>(c));
      c = in.get();
    }

    return token;
  };

  const string magic = read_token();
  if (magic != "P5") {
    throw runtime_error("unsupported PGM variant (expected P5): " + path);
  }

  const string width_token = read_token();
  const string height_token = read_token();
  const string maxval_token = read_token();
  if (width_token.empty() || height_token.empty() || maxval_token.empty()) {
    throw runtime_error("truncated PGM header: " + path);
  }

  if (maxval_token != "255") {
    throw runtime_error("only 8-bit PGM files (maxval 255) are supported: " +
                             path);
  }

  Image image;
  image.width = stoi(width_token);
  image.height = stoi(height_token);
  if (image.width <= 0 || image.height <= 0) {
    throw runtime_error("invalid PGM dimensions: " + path);
  }

  image.gray.resize(image.pixels());
  in.read(reinterpret_cast<char*>(image.gray.data()),
          static_cast<streamsize>(image.gray.size()));
  if (in.gcount() != static_cast<streamsize>(image.gray.size())) {
    throw runtime_error("truncated PGM pixel data: " + path);
  }

  return image;
}
}

Image load_gray(const string& path) {
  if (lowercase_extension(path) == ".pgm") {
    return load_pgm(path);
  }

  int width = 0;
  int height = 0;
  int channels = 0;
  unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, 1);
  if (data == nullptr) {
    const char* reason = stbi_failure_reason();
    throw runtime_error("cannot load image '" + path + "': " +
                             (reason != nullptr ? reason : "unknown error"));
  }

  if (width <= 0 || height <= 0) {
    stbi_image_free(data);
    throw runtime_error("image has invalid dimensions: " + path);
  }

  Image image;
  image.width = width;
  image.height = height;
  image.gray.resize(image.pixels());
  for (size_t i = 0; i < image.pixels(); ++i) {
    image.gray[i] = data[i];
  }

  stbi_image_free(data);
  return image;
}

void write_pgm(const string& path, const Image& image) {
  ofstream out(path, ios::binary);
  if (!out) {
    throw runtime_error("cannot open file for writing: " + path);
  }

  out << "P5\n" << image.width << ' ' << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.gray.data()),
            static_cast<streamsize>(image.gray.size()));
  if (!out) {
    throw runtime_error("failed while writing PGM file: " + path);
  }
}

void save_gray(const string& path, const Image& image) {
  if (image.width <= 0 || image.height <= 0) {
    throw runtime_error("refusing to save an empty image: " + path);
  }

  const string ext = lowercase_extension(path);
  if (ext == ".pgm" || ext.empty()) {
    write_pgm(path, image);
    return;
  }

  if (ext == ".png") {
    const int ok = stbi_write_png(path.c_str(), image.width, image.height, 1,
                                  image.gray.data(), image.width);
    if (ok == 0) {
      throw runtime_error("cannot write PNG file: " + path);
    }

    return;
  }

  throw runtime_error(
      "unsupported output extension '" + ext + "' (use .png or .pgm): " + path);
}
}
