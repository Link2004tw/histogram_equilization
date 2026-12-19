#ifndef TIMER_H
#define TIMER_H

#ifdef __cplusplus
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