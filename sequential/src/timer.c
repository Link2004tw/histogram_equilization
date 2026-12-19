#include "timer.h"
#include <windows.h>

static double g_freq_ms = 0.0;

static void init_freq(void) {
    if (g_freq_ms == 0.0) {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        g_freq_ms = (double)freq.QuadPart / 1000.0;
    }
}

void timer_start(timer_t* t) {
    init_freq();
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    t->start_time = (double)counter.QuadPart / g_freq_ms;
}

double timer_elapsed_ms(const timer_t* t) {
    init_freq();
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    double now = (double)counter.QuadPart / g_freq_ms;
    return now - t->start_time;
}