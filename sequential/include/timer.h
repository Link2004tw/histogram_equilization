#ifndef TIMER_H
#define TIMER_H

#ifdef __cplusplus

#include <chrono>

namespace util {

/* Header-only monotonic timer (used by the C++ build, which does not
 * link timer.c). */
class Timer {
public:
  void start() { start_time = clock::now(); }

  double elapsed_ms() const {
    const std::chrono::duration<double, std::milli> delta =
        clock::now() - start_time;
    return delta.count();
  }

private:
  using clock = std::chrono::steady_clock;
  clock::time_point start_time = clock::now();
};

} // namespace util

extern "C" {
#endif

typedef struct {
    double start_time;
} timer_t;

void timer_start(timer_t* t);
double timer_elapsed_ms(const timer_t* t);

#ifdef __cplusplus
}
#endif

#endif