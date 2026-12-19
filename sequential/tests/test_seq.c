#include "histeq_common.h"
#include "image_io.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

static void expect(int condition, const char* name) {
    if (condition) {
        printf("PASS  %s\n", name);
    } else {
        printf("FAIL  %s\n", name);
        ++g_failures;
    }
}

static histeq_pixel_array_t equalize(const uint8_t* input, size_t n, int max_level) {
    histeq_pixel_array_t output = { NULL, 0, 0 };
    output.data = (uint8_t*)malloc(n);
    output.size = n;
    output.capacity = n;

    histeq_histogram_t hist = histeq_histogram_create();
    histeq_build_histogram(input, n, &hist);

    histeq_lut_t lut = histeq_lut_create();
    histeq_build_lut(&hist, n, max_level, &lut);

    histeq_apply_lut(input, output.data, n, &lut);

    histeq_histogram_destroy(&hist);
    histeq_lut_destroy(&lut);
    return output;
}

static histeq_pixel_array_t reference_equalize(const uint8_t* input, size_t n, int max_level) {
    histeq_pixel_array_t output = { NULL, 0, 0 };
    output.data = (uint8_t*)malloc(n);
    output.size = n;
    output.capacity = n;

    uint64_t counts[HISTEQ_BINS] = { 0 };
    for (size_t i = 0; i < n; ++i) {
        ++counts[input[i]];
    }

    for (size_t i = 0; i < n; ++i) {
        uint64_t cum = 0;
        for (int v = 0; v <= input[i]; ++v) {
            cum += counts[v];
        }
        output.data[i] = (uint8_t)((cum * (uint64_t)max_level) / (uint64_t)n);
    }
    return output;
}

static void test_brief_example(void) {
    const uint8_t input_data[] = {
        3, 2, 4, 5,
        7, 7, 8, 2,
        3, 1, 2, 3,
        5, 4, 6, 7,
    };
    const size_t n = 16;

    const uint8_t expected_data[] = {
        8, 5, 11, 13,
        18, 18, 20, 5,
        8, 1, 5, 8,
        13, 11, 15, 18,
    };

    histeq_histogram_t hist = histeq_histogram_create();
    histeq_build_histogram(input_data, n, &hist);

    const uint64_t expected_hist[] = { 0, 1, 3, 3, 2, 2, 1, 3, 1 };
    int hist_ok = 1;
    for (int v = 0; v < 9; ++v) {
        hist_ok = hist_ok && hist.data[v] == expected_hist[v];
    }
    expect(hist_ok, "4x4 example: histogram counts");

    histeq_lut_t lut = histeq_lut_create();
    histeq_build_lut(&hist, n, 20, &lut);

    const uint8_t expected_lut[] = { 0, 1, 5, 8, 11, 13, 15, 18, 20 };
    int lut_ok = 1;
    for (int v = 0; v < 9; ++v) {
        lut_ok = lut_ok && lut.data[v] == expected_lut[v];
    }
    expect(lut_ok, "4x4 example: LUT values");

    histeq_pixel_array_t output = equalize(input_data, n, 20);
    int output_ok = 1;
    for (size_t i = 0; i < n; ++i) {
        output_ok = output_ok && output.data[i] == expected_data[i];
    }
    expect(output_ok, "4x4 example: output matches the brief exactly");

    free(output.data);
    histeq_histogram_destroy(&hist);
    histeq_lut_destroy(&lut);
}

static void test_single_pixel(void) {
    const uint8_t input_data[] = { 100 };
    histeq_pixel_array_t output = equalize(input_data, 1, 255);
    expect(output.size == 1 && output.data[0] == 255, "1x1 image: single pixel maps to max level");
    free(output.data);
}

static void test_constant_images(void) {
    const size_t n = 64 * 64;
    uint8_t* black = (uint8_t*)malloc(n);
    memset(black, 0, n);
    histeq_pixel_array_t black_out = equalize(black, n, 255);
    int black_ok = 1;
    for (size_t i = 0; i < n; ++i) black_ok = black_ok && black_out.data[i] == 255;
    expect(black_ok, "all-black image: every pixel becomes the max level");
    free(black);
    free(black_out.data);

    uint8_t* constant = (uint8_t*)malloc(n);
    memset(constant, 77, n);
    histeq_pixel_array_t constant_out = equalize(constant, n, 255);
    int constant_ok = 1;
    for (size_t i = 0; i < n; ++i) constant_ok = constant_ok && constant_out.data[i] == 255;
    expect(constant_ok, "constant image: every pixel becomes the max level");
    free(constant);
    free(constant_out.data);
}

static void test_full_range_ramp(void) {
    uint8_t* input = (uint8_t*)malloc(HISTEQ_BINS);
    for (int v = 0; v < HISTEQ_BINS; ++v) input[v] = (uint8_t)v;

    histeq_pixel_array_t output = equalize(input, HISTEQ_BINS, 255);
    int monotonic = 1;
    for (size_t i = 1; i < output.size; ++i) {
        monotonic = monotonic && output.data[i] >= output.data[i - 1];
    }
    expect(monotonic, "full-range ramp: output is non-decreasing");
    expect(output.data[0] == 0, "full-range ramp: darkest pixel stays 0");
    expect(output.data[output.size - 1] == 255, "full-range ramp: brightest pixel stays 255");
    free(input);
    free(output.data);
}

static void test_random_against_reference(void) {
    const size_t n = 512 * 512;
    uint8_t* input = (uint8_t*)malloc(n);
    uint32_t state = 12345;
    for (size_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        input[i] = (uint8_t)(state >> 24);
    }

    histeq_pixel_array_t fast = equalize(input, n, 255);
    histeq_pixel_array_t reference = reference_equalize(input, n, 255);
    int max_diff = 0;
    int equal = histeq_compare(fast.data, reference.data, fast.size, &max_diff);
    expect(equal, "512x512 random image: identical to the naive reference");
    if (!equal) printf("      max difference: %d\n", max_diff);

    histeq_pixel_array_t fast20 = equalize(input, n, 20);
    histeq_pixel_array_t reference20 = reference_equalize(input, n, 20);
    int max_diff20 = 0;
    expect(histeq_compare(fast20.data, reference20.data, fast20.size, &max_diff20),
           "512x512 random image: max level 20 matches the reference");

    free(input);
    free(fast.data);
    free(reference.data);
    free(fast20.data);
    free(reference20.data);
}

static void test_pgm_round_trip(void) {
    const uint8_t pixels[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
    histeq_image_t image = histeq_image_create();
    image.width = 3;
    image.height = 3;
    if (histeq_image_resize(&image, 3, 3) != 0) {
        expect(0, "PGM round trip: failed to allocate image");
        return;
    }
    memcpy(image.gray.data, pixels, 9);

    const char* path = "test_roundtrip.pgm";
    int write_result = image_io_write_pgm(path, &image);
    expect(write_result == 0, "PGM round trip: write succeeded");

    histeq_image_t loaded = histeq_image_create();
    int load_result = image_io_load_gray(path, &loaded);
    remove(path);
    expect(load_result == 0, "PGM round trip: load succeeded");

    expect(loaded.width == 3 && loaded.height == 3, "PGM round trip: dimensions");
    int max_diff = 0;
    expect(histeq_compare(loaded.gray.data, pixels, 9, &max_diff), "PGM round trip: pixel data is preserved");

    histeq_image_destroy(&image);
    histeq_image_destroy(&loaded);
}

int main(void) {
    test_brief_example();
    test_single_pixel();
    test_constant_images();
    test_full_range_ramp();
    test_random_against_reference();
    test_pgm_round_trip();

    if (g_failures == 0) {
        printf("\nAll tests passed.\n");
        return 0;
    }
    printf("\n%d test(s) failed.\n", g_failures);
    return 1;
}