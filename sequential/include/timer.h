// timer.h -- small wall-clock timer used for the measurements.
#ifndef TIMER_H
#define TIMER_H

#include <chrono>

namespace util {

class Timer {
 public:
  void start() { start_ = std::chrono::steady_clock::now(); }

  // Elapsed milliseconds since start().
  double elapsed_ms() const {
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(now - start_).count();
  }

 private:
  std::chrono::steady_clock::time_point start_{};
};

}  // namespace util

#endif  // TIMER_H
