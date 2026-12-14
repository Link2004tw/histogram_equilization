// seq_main.cpp -- sequential histogram equalization.
//
// Usage:
//   seq <input> <output> [--max-level N] [--repeat R] [--compare ref]
//       [--csv file] [--quiet]
//
// The reported "compute" time covers only the algorithm (histogram, LUT,
// remapping) and excludes disk I/O, so it can be compared fairly with the
// OpenMP and MPI versions. The total time (load + compute + write) is reported
// as well.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "histeq_common.h"
#include "image_io.h"
#include "timer.h"

namespace {

struct Options {
  std::string input;
  std::string output;
  std::string compare_path;
  std::string csv_path;
  std::string dump_gray_path;
  int max_level = 255;
  int repeat = 1;
  bool quiet = false;
};

void print_usage(const char* program) {
  std::cout
      << "Usage: " << program
      << " <input> <output> [--max-level N] [--repeat R] [--compare ref]\n"
         "       [--csv file] [--dump-gray file] [--quiet]\n\n"
         "  input, output   image paths; .png and .pgm are supported\n"
         "  --max-level N   highest output intensity (1..255, default 255)\n"
         "  --repeat R      run the computation R times and report the mean\n"
         "  --compare ref   compare the result with another image\n"
         "  --csv file      append a row of timings to a CSV file\n"
         "  --dump-gray f   save the loaded 8-bit grayscale input as PGM\n"
         "  --quiet         only print the machine-readable RESULT line\n";
}

// Accepts "--flag value" and "--flag=value". Returns false when the argument
// is not a recognised flag.
bool parse_int_option(const std::string& name, const std::string& arg,
                      int argc, char** argv, int& i, int& value,
                      std::string& error) {
  std::string text;
  if (arg == name) {
    if (i + 1 >= argc) {
      error = "missing value for " + name;
      return false;
    }
    text = argv[++i];
  } else if (arg.rfind(name + "=", 0) == 0) {
    text = arg.substr(name.size() + 1);
  } else {
    return false;
  }

  char* end = nullptr;
  const long parsed = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0') {
    error = "invalid integer for " + name + ": '" + text + "'";
    return false;
  }
  value = static_cast<int>(parsed);
  return true;
}

// Returns false when the argument is not a recognised flag.
bool parse_string_option(const std::string& name, const std::string& arg,
                         int argc, char** argv, int& i, std::string& value,
                         std::string& error) {
  if (arg == name) {
    if (i + 1 >= argc) {
      error = "missing value for " + name;
      return false;
    }
    value = argv[++i];
    return true;
  }
  if (arg.rfind(name + "=", 0) == 0) {
    value = arg.substr(name.size() + 1);
    return true;
  }
  return false;
}

bool parse_args(int argc, char** argv, Options& options) {
  std::vector<std::string> positional;
  std::string error;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      std::exit(0);
    }
    if (arg == "--quiet") {
      options.quiet = true;
      continue;
    }
    if (parse_int_option("--max-level", arg, argc, argv, i, options.max_level,
                         error) ||
        parse_int_option("--repeat", arg, argc, argv, i, options.repeat,
                         error) ||
        parse_string_option("--compare", arg, argc, argv, i,
                            options.compare_path, error) ||
        parse_string_option("--csv", arg, argc, argv, i, options.csv_path,
                            error) ||
        parse_string_option("--dump-gray", arg, argc, argv, i,
                            options.dump_gray_path, error)) {
      continue;
    }
    if (!error.empty()) {
      std::cerr << "error: " << error << "\n";
      return false;
    }
    if (arg.size() > 1 && arg[0] == '-') {
      std::cerr << "error: unknown option '" << arg << "'\n";
      return false;
    }
    positional.push_back(arg);
  }

  if (positional.size() != 2) {
    std::cerr << "error: expected <input> and <output>, got "
              << positional.size() << " positional argument(s)\n";
    print_usage(argv[0]);
    return false;
  }
  options.input = positional[0];
  options.output = positional[1];

  if (options.max_level < 1 || options.max_level > 255) {
    std::cerr << "error: --max-level must be between 1 and 255\n";
    return false;
  }
  if (options.repeat < 1 || options.repeat > 1000) {
    std::cerr << "error: --repeat must be between 1 and 1000\n";
    return false;
  }
  return true;
}

std::string quote_csv(const std::string& text) {
  std::string out = "\"";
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

std::string timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
#ifdef _WIN32
  localtime_s(&local, &now);
#else
  localtime_r(&now, &local);
#endif
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%S", &local);
  return std::string(buffer);
}

void append_csv(const Options& options, const io::Image& image, int max_level,
                double compute_mean_ms, double compute_min_ms,
                double total_ms, uint64_t checksum) {
  // Append to the CSV, writing the header only for a new or empty file.
  bool needs_header = true;
  {
    std::ifstream probe(options.csv_path, std::ios::binary | std::ios::ate);
    if (probe.is_open()) {
      needs_header = probe.tellg() == std::streampos(0);
    }
  }

  std::ofstream file(options.csv_path, std::ios::binary | std::ios::app);
  if (!file) {
    throw std::runtime_error("cannot open CSV file: " + options.csv_path);
  }
  if (needs_header) {
    file << "timestamp,version,image,width,height,pixels,workers,max_level,"
            "repeats,compute_ms_mean,compute_ms_min,total_ms,checksum\n";
  }

  std::ostringstream row;
  row << quote_csv(timestamp()) << ",seq," << quote_csv(options.input) << ','
      << image.width << ',' << image.height << ',' << image.pixels() << ",1,"
      << max_level << ',' << options.repeat << ',' << std::fixed
      << std::setprecision(4) << compute_mean_ms << ',' << compute_min_ms << ','
      << total_ms << ",0x" << std::hex << std::setw(16) << std::setfill('0')
      << checksum;
  file << row.str() << '\n';
  if (!file) {
    throw std::runtime_error("failed while writing CSV file: " + options.csv_path);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_args(argc, argv, options)) {
    return 1;
  }

  try {
    util::Timer timer;

    // ---- I/O: load ---------------------------------------------------------
    timer.start();
    const io::Image input = io::load_gray(options.input);
    const double load_ms = timer.elapsed_ms();

    if (input.pixels() == 0) {
      std::cerr << "error: input image is empty\n";
      return 1;
    }

    if (!options.dump_gray_path.empty()) {
      io::save_gray(options.dump_gray_path, input);
    }

    // ---- Compute: histogram + LUT + remap (the measured section) -----------
    io::Image output;
    output.width = input.width;
    output.height = input.height;
    output.gray.resize(input.pixels());

    std::vector<double> compute_times;
    compute_times.reserve(static_cast<std::size_t>(options.repeat));
    for (int run = 0; run < options.repeat; ++run) {
      timer.start();
      const std::vector<uint64_t> hist =
          histeq::build_histogram(input.gray.data(), input.gray.size());
      const std::vector<uint8_t> lut =
          histeq::build_lut(hist, input.gray.size(), options.max_level);
      histeq::apply_lut(input.gray.data(), output.gray.data(),
                        input.gray.size(), lut);
      compute_times.push_back(timer.elapsed_ms());
    }

    double compute_sum = 0.0;
    double compute_min = compute_times.front();
    for (const double t : compute_times) {
      compute_sum += t;
      compute_min = std::min(compute_min, t);
    }
    const double compute_mean = compute_sum / compute_times.size();

    // ---- I/O: save ---------------------------------------------------------
    timer.start();
    io::save_gray(options.output, output);
    const double save_ms = timer.elapsed_ms();
    const double total_ms = load_ms + compute_mean + save_ms;

    const uint64_t output_checksum =
        histeq::checksum(output.gray.data(), output.gray.size());

    // ---- Verification ------------------------------------------------------
    bool compared_ok = true;
    int compared_max_diff = 0;
    if (!options.compare_path.empty()) {
      const io::Image reference = io::load_gray(options.compare_path);
      if (reference.width != output.width || reference.height != output.height) {
        std::cerr << "error: reference image has different dimensions\n";
        return 1;
      }
      compared_ok = histeq::compare(output.gray.data(), reference.gray.data(),
                                    output.gray.size(), compared_max_diff);
    }

    // ---- Report ------------------------------------------------------------
    if (!options.quiet) {
      std::cout << "image    : " << options.input << " (" << input.width << "x"
                << input.height << ", " << input.pixels() << " pixels)\n";
      std::cout << "output   : " << options.output << "\n";
      std::cout << "max level: " << options.max_level << "\n";
      std::cout << "repeats  : " << options.repeat << "\n";
      std::cout << "compute  : " << compute_mean << " ms (mean), "
                << compute_min << " ms (min)\n";
      std::cout << "total    : " << total_ms << " ms (load " << load_ms
                << " + compute " << compute_mean << " + save " << save_ms
                << ")\n";
      char checksum_text[32];
      std::snprintf(checksum_text, sizeof(checksum_text), "0x%016llx",
                    static_cast<unsigned long long>(output_checksum));
      std::cout << "checksum : " << checksum_text << "\n";
      if (!options.compare_path.empty()) {
        std::cout << "compare  : " << options.compare_path << " -> "
                  << (compared_ok ? "MATCH" : "MISMATCH")
                  << " (max diff " << compared_max_diff << ")\n";
      }
    }

    std::printf(
        "RESULT,version=seq,width=%d,height=%d,pixels=%zu,workers=1,"
        "max_level=%d,repeats=%d,compute_ms=%.4f,compute_ms_min=%.4f,"
        "total_ms=%.4f,checksum=0x%016llx\n",
        input.width, input.height, input.pixels(), options.max_level,
        options.repeat, compute_mean, compute_min, total_ms,
        static_cast<unsigned long long>(output_checksum));

    if (!options.csv_path.empty()) {
      append_csv(options, input, options.max_level, compute_mean, compute_min,
                 total_ms, output_checksum);
    }

    return compared_ok ? 0 : 2;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
