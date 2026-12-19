#ifndef HISTEQ_COMMON_H
#define HISTEQ_COMMON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <vector>

namespace histeq {

constexpr int kBins = 256;

/* C++ API (used by the .cpp implementation and tests) */
std::vector<uint64_t> build_histogram(const uint8_t* pixels, size_t n);
std::vector<uint8_t> build_lut(const std::vector<uint64_t>& hist,
                               size_t n, int max_level);
void apply_lut(const uint8_t* in, uint8_t* out, size_t n,
               const std::vector<uint8_t>& lut);
uint64_t checksum(const uint8_t* pixels, size_t n);
bool compare(const uint8_t* a, const uint8_t* b, size_t n, int& max_diff);

} // namespace histeq
#endif

#define HISTEQ_BINS 256

typedef struct {
    uint64_t* data;
    size_t size;
    size_t capacity;
} histeq_histogram_t;

typedef struct {
    uint8_t* data;
    size_t size;
    size_t capacity;
} histeq_lut_t;

typedef struct {
    uint8_t* data;
    size_t size;
    size_t capacity;
} histeq_pixel_array_t;

typedef struct {
    int width;
    int height;
    histeq_pixel_array_t gray;
} histeq_image_t;

/* Histogram operations */
histeq_histogram_t histeq_histogram_create(void);
void histeq_histogram_destroy(histeq_histogram_t* h);
int histeq_histogram_resize(histeq_histogram_t* h, size_t new_size);
int histeq_build_histogram(const uint8_t* pixels, size_t n, histeq_histogram_t* out_hist);

/* LUT operations */
histeq_lut_t histeq_lut_create(void);
void histeq_lut_destroy(histeq_lut_t* lut);
int histeq_lut_resize(histeq_lut_t* lut, size_t new_size);
int histeq_build_lut(const histeq_histogram_t* hist, size_t n, int max_level, histeq_lut_t* out_lut);

/* Apply LUT */
void histeq_apply_lut(const uint8_t* in, uint8_t* out, size_t n, const histeq_lut_t* lut);

/* Utility */
uint64_t histeq_checksum(const uint8_t* pixels, size_t n);
int histeq_compare(const uint8_t* a, const uint8_t* b, size_t n, int* max_diff);

/* Image operations */
histeq_image_t histeq_image_create(void);
void histeq_image_destroy(histeq_image_t* img);
int histeq_image_resize(histeq_image_t* img, int width, int height);

#endif