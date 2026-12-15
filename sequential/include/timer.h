#ifndef TIMER_H
#define TIMER_H

#include <chrono>

namespace util {
using namespace std;
class Timer {

 public:
  void start() { start_ = chrono::steady_clock::now(); }
  double elapsed_ms() const {
    const auto now = chrono::steady_clock::now();
    return chrono::duration<double, milli>(now - start_).count();
  }

 private:
  chrono::steady_clock::time_point start_{};
};
}

#endif
