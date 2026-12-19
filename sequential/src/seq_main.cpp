#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

#include "histeq_common.h"
#include "image_io.h"
#include "timer.h"

namespace {

struct Options {
  const char* input = nullptr;
  const char* output = nullptr;
  const char* compare_path = nullptr;
  const char* csv_path = nullptr;
  const char* dump_gray_path = nullptr;
  int max_level = 255;
  int repeat = 1;
  bool quiet = false;
  bool help = false;
};

void print_usage(const char* program) {
  printf("Usage: %s <input> <output> [--max-level N] [--repeat R] [--compare ref]\n"
         "       [--csv file] [--dump-gray file] [--quiet]\n\n"
         "  input, output   image paths; .png and .pgm are supported\n"
         "  --max-level N   highest output intensity (1..255, default 255)\n"
         "  --repeat R      run the computation R times and report the mean\n"
         "  --compare ref   compare the result with another image\n"
         "  --csv file      append a row of timings to a CSV file\n"
         "  --dump-gray f   save the loaded 8-bit grayscale input as PGM\n"
         "  --quiet         only print the machine-readable RESULT line\n",
         program);
}

bool parse_int(const char* text, int& value) {
  char* endptr = nullptr;
  long val = std::strtol(text, &endptr, 10);
  if (endptr == text || *endptr != '\0') {
    return false;
  }
  value = static_cast<int>(val);
  return true;
}

bool parse_args(int argc, char** argv, Options& options) {
  const char* positional[2] = {nullptr, nullptr};
  int pos_count = 0;

  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
      print_usage(argv[0]);
      options.help = true;
      return true;
    }

    if (std::strcmp(arg, "--quiet") == 0) {
      options.quiet = true;
      continue;
    }

    if (std::strcmp(arg, "--max-level") == 0 || std::strcmp(arg, "--repeat") == 0) {
      if (i + 1 >= argc) {
        fprintf(stderr, "error: missing value for %s\n", arg);
        return false;
      }
      int parsed = 0;
      if (!parse_int(argv[i + 1], parsed)) {
        fprintf(stderr, "error: invalid integer for %s: '%s'\n", arg, argv[i + 1]);
        return false;
      }
      ++i;
      if (std::strcmp(arg, "--max-level") == 0) {
        options.max_level = parsed;
      } else {
        options.repeat = parsed;
      }
      continue;
    }

    if (std::strcmp(arg, "--compare") == 0 || std::strcmp(arg, "--csv") == 0 || std::strcmp(arg, "--dump-gray") == 0) {
      if (i + 1 >= argc) {
        fprintf(stderr, "error: missing value for %s\n", arg);
        return false;
      }
      const char* value = argv[++i];
      if (std::strcmp(arg, "--compare") == 0) {
        options.compare_path = value;
      } else if (std::strcmp(arg, "--csv") == 0) {
        options.csv_path = value;
      } else {
        options.dump_gray_path = value;
      }
      continue;
    }

    if (arg[0] == '-' && arg[1] != '\0') {
      fprintf(stderr, "error: unknown option '%s'\n", arg);
      return false;
    }

    if (pos_count < 2) {
      positional[pos_count++] = arg;
    } else {
      fprintf(stderr, "error: too many positional arguments\n");
      return false;
    }
  }

  if (pos_count != 2) {
    fprintf(stderr,
            "error: expected <input> and <output>, got %d positional argument(s)\n",
            pos_count);
    print_usage(argv[0]);
    return false;
  }

  options.input = positional[0];
  options.output = positional[1];
  if (options.max_level < 1 || options.max_level > 255) {
    fprintf(stderr, "error: --max-level must be between 1 and 255\n");
    return false;
  }

  if (options.repeat < 1 || options.repeat > 1000) {
    fprintf(stderr, "error: --repeat must be between 1 and 1000\n");
    return false;
  }

  return true;
}

void quote_csv(const char* text, char* out, size_t out_size) {
  if (out_size == 0) {
    return;
  }
  size_t len = std::strlen(text);
  size_t pos = 0;
  if (pos < out_size - 1) out[pos++] = '"';
  for (size_t i = 0; i < len && pos < out_size - 1; ++i) {
    if (text[i] == '"') {
      if (pos + 1 < out_size - 1) {
        out[pos++] = '"';
        out[pos++] = '"';
      }
    } else {
      out[pos++] = text[i];
    }
  }
  if (pos < out_size - 1) out[pos++] = '"';
  out[pos] = '\0';
}

FILE* open_file(const char* path, const char* mode) {
#ifdef _WIN32
  FILE* file = nullptr;
  if (fopen_s(&file, path, mode) != 0) {
    return nullptr;
  }
  return file;
#else
  return fopen(path, mode);
#endif
}

bool append_csv(const Options& options, const io::Image& image, int max_level,
                double compute_mean_ms, double compute_min_ms,
                double total_ms, uint64_t checksum) {
  bool needs_header = true;
  FILE* probe = open_file(options.csv_path, "rb");
  if (probe != nullptr) {
    if (fseek(probe, 0, SEEK_END) == 0) {
      const long size = ftell(probe);
      needs_header = size == 0;
    } else {
      needs_header = false;
    }
    fclose(probe);
  }

  FILE* file = open_file(options.csv_path, "ab");
  if (file == nullptr) {
    return false;
  }

  bool ok = true;
  if (needs_header) {
    ok = fputs("version,image,width,height,pixels,workers,max_level,"
               "repeats,compute_ms_mean,compute_ms_min,total_ms,checksum\n",
               file) >= 0;
  }

  char times[128];
  snprintf(times, sizeof(times), "%.4f,%.4f,%.4f", compute_mean_ms,
           compute_min_ms, total_ms);
  char checksum_text[32];
  snprintf(checksum_text, sizeof(checksum_text), "0x%016llx",
           static_cast<unsigned long long>(checksum));
  
  char quoted_input[1024];
  quote_csv(options.input, quoted_input, sizeof(quoted_input));
  
  char row[2048];
  snprintf(row, sizeof(row),
           "seq,%s,%d,%d,%zu,1,%d,%d,%s,%s",
           quoted_input,
           image.width, image.height, image.pixels(),
           max_level, options.repeat,
           times, checksum_text);
  
  ok = ok && fputs(row, file) >= 0 && fputc('\n', file) != EOF;
  if (fclose(file) != 0) {
    ok = false;
  }
  return ok;
}

} // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_args(argc, argv, options)) {
    return 1;
  }

  if (options.help) {
    return 0;
  }

  try {
    util::Timer timer;
    timer.start();
    const io::Image input = io::load_gray(options.input);
    const double load_ms = timer.elapsed_ms();
    if (input.pixels() == 0) {
      fprintf(stderr, "error: input image is empty\n");
      return 1;
    }

    if (options.dump_gray_path) {
      io::save_gray(options.dump_gray_path, input);
    }

    io::Image output;
    output.width = input.width;
    output.height = input.height;
    output.gray.resize(input.pixels());
    double compute_sum = 0.0;
    double compute_min = 0.0;
    for (int run = 0; run < options.repeat; ++run) {
      timer.start();
      const std::vector<uint64_t> hist =
          histeq::build_histogram(input.gray.data(), input.gray.size());
      const std::vector<uint8_t> lut =
          histeq::build_lut(hist, input.gray.size(), options.max_level);
      histeq::apply_lut(input.gray.data(), output.gray.data(),
                        input.gray.size(), lut);
      const double t = timer.elapsed_ms();
      compute_sum += t;
      if (run == 0 || t < compute_min) {
        compute_min = t;
      }
    }

    const double compute_mean = compute_sum / options.repeat;
    timer.start();
    io::save_gray(options.output, output);
    const double save_ms = timer.elapsed_ms();
    const double total_ms = load_ms + compute_mean + save_ms;
    const uint64_t output_checksum =
        histeq::checksum(output.gray.data(), output.gray.size());
    bool compared_ok = true;
    int compared_max_diff = 0;
    if (options.compare_path) {
      const io::Image reference = io::load_gray(options.compare_path);
      if (reference.width != output.width || reference.height != output.height) {
        fprintf(stderr, "error: reference image has different dimensions\n");
        return 1;
      }

      compared_ok = histeq::compare(output.gray.data(), reference.gray.data(),
                                    output.gray.size(), compared_max_diff);
    }

    if (!options.quiet) {
      char checksum_text[32];
      snprintf(checksum_text, sizeof(checksum_text), "0x%016llx",
               static_cast<unsigned long long>(output_checksum));
      printf("image    : %s (%dx%d, %zu pixels)\n", options.input,
             input.width, input.height, input.pixels());
      printf("output   : %s\n", options.output);
      printf("max level: %d\n", options.max_level);
      printf("repeats  : %d\n", options.repeat);
      printf("compute  : %g ms (mean), %g ms (min)\n", compute_mean, compute_min);
      printf("total    : %g ms (load %g + compute %g + save %g)\n", total_ms,
             load_ms, compute_mean, save_ms);
      printf("checksum : %s\n", checksum_text);
      if (options.compare_path) {
        printf("compare  : %s -> %s (max diff %d)\n",
               options.compare_path,
               compared_ok ? "MATCH" : "MISMATCH", compared_max_diff);
      }
    }

    printf(
        "RESULT,version=seq,width=%d,height=%d,pixels=%zu,workers=1,"
        "max_level=%d,repeats=%d,compute_ms=%.4f,compute_ms_min=%.4f,"
        "total_ms=%.4f,checksum=0x%016llx\n",
        input.width, input.height, input.pixels(), options.max_level,
        options.repeat, compute_mean, compute_min, total_ms,
        static_cast<unsigned long long>(output_checksum));
    if (options.csv_path) {
      if (!append_csv(options, input, options.max_level, compute_mean,
                      compute_min, total_ms, output_checksum)) {
        fprintf(stderr, "error: cannot write CSV file\n");
        return 1;
      }
    }

    return compared_ok ? 0 : 2;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  } catch (...) {
    fprintf(stderr, "error: unknown exception\n");
    return 1;
  }
}
