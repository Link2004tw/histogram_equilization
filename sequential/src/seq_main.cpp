#include <cstdio>
#include <string>
#include <vector>

#include "histeq_common.h"
#include "image_io.h"
#include "timer.h"

using namespace std;

namespace {
struct Options {
  string input;
  string output;
  string compare_path;
  string csv_path;
  string dump_gray_path;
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

bool parse_int(const string& text, int& value) {
  size_t pos = 0;
  try {
    value = stoi(text, &pos);
  } catch (...) {
    return false;
  }

  return pos == text.size();
}

bool option_value(int argc, char** argv, int& i, string& value,
                  string& error) {
  if (i + 1 >= argc) {
    error = "missing value";
    return false;
  }

  value = argv[++i];
  return true;
}

bool parse_args(int argc, char** argv, Options& options) {
  vector<string> positional;
  for (int i = 1; i < argc; ++i) {
    const string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      options.help = true;
      return true;
    }

    if (arg == "--quiet") {
      options.quiet = true;
      continue;
    }

    if (arg == "--max-level" || arg == "--repeat") {
      string text;
      string error;
      int parsed = 0;
      const bool have_value =
          option_value(argc, argv, i, text, error) && parse_int(text, parsed);
      if (!have_value) {
        if (error.empty()) {
          fprintf(stderr, "error: invalid integer for %s: '%s'\n", arg.c_str(),
                  text.c_str());
        } else {
          fprintf(stderr, "error: %s for %s\n", error.c_str(), arg.c_str());
        }

        return false;
      }

      if (arg == "--max-level") {
        options.max_level = parsed;
      } else {
        options.repeat = parsed;
      }

      continue;
    }

    if (arg == "--compare" || arg == "--csv" || arg == "--dump-gray") {
      string text;
      string error;
      if (!option_value(argc, argv, i, text, error)) {
        fprintf(stderr, "error: %s for %s\n", error.c_str(), arg.c_str());
        return false;
      }

      if (arg == "--compare") {
        options.compare_path = text;
      } else if (arg == "--csv") {
        options.csv_path = text;
      } else {
        options.dump_gray_path = text;
      }

      continue;
    }

    if (arg.size() > 1 && arg[0] == '-') {
      fprintf(stderr, "error: unknown option '%s'\n", arg.c_str());
      return false;
    }

    positional.push_back(arg);
  }

  if (positional.size() != 2) {
    fprintf(stderr,
            "error: expected <input> and <output>, got %zu positional argument(s)\n",
            positional.size());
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

string quote_csv(const string& text) {
  string out = "\"";
  for (const char c : text) {
    if (c == '"') {
      out += "\"\"";
    } else {
      out += c;
    }
  }

  out += '"';
  return out;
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
  FILE* probe = open_file(options.csv_path.c_str(), "rb");
  if (probe != nullptr) {
    if (fseek(probe, 0, SEEK_END) == 0) {
      needs_header = ftell(probe) == 0;
    }

    fclose(probe);
  }

  FILE* file = open_file(options.csv_path.c_str(), "ab");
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
  const string row = "seq," + quote_csv(options.input) + "," +
                     to_string(image.width) + "," + to_string(image.height) +
                     "," + to_string(image.pixels()) + ",1," +
                     to_string(max_level) + "," + to_string(options.repeat) +
                     "," + times + "," + checksum_text;
  ok = ok && fputs(row.c_str(), file) >= 0 && fputc('\n', file) != EOF;
  if (fclose(file) != 0) {
    ok = false;
  }

  return ok;
}
}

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

    if (!options.dump_gray_path.empty()) {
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
      const vector<uint64_t> hist =
          histeq::build_histogram(input.gray.data(), input.gray.size());
      const vector<uint8_t> lut =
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
    if (!options.compare_path.empty()) {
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
      printf("image    : %s (%dx%d, %zu pixels)\n", options.input.c_str(),
             input.width, input.height, input.pixels());
      printf("output   : %s\n", options.output.c_str());
      printf("max level: %d\n", options.max_level);
      printf("repeats  : %d\n", options.repeat);
      printf("compute  : %g ms (mean), %g ms (min)\n", compute_mean, compute_min);
      printf("total    : %g ms (load %g + compute %g + save %g)\n", total_ms,
             load_ms, compute_mean, save_ms);
      printf("checksum : %s\n", checksum_text);
      if (!options.compare_path.empty()) {
        printf("compare  : %s -> %s (max diff %d)\n",
               options.compare_path.c_str(),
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
    if (!options.csv_path.empty()) {
      if (!append_csv(options, input, options.max_level, compute_mean,
                      compute_min, total_ms, output_checksum)) {
        fprintf(stderr, "error: cannot write CSV file\n");
        return 1;
      }
    }

    return compared_ok ? 0 : 2;
  } catch (...) {
    fprintf(stderr, "error: unknown exception\n");
    return 1;
  }
}
