#include "histeq_common.h"
#include <stdlib.h>
#include <string.h>

/* Histogram */

histeq_histogram_t histeq_histogram_create(void) {
    histeq_histogram_t h = { NULL, 0, 0 };
    return h;
}

void histeq_histogram_destroy(histeq_histogram_t* h) {
    if (h && h->data) {
        free(h->data);
        h->data = NULL;
        h->size = 0;
        h->capacity = 0;
    }
}

int histeq_histogram_resize(histeq_histogram_t* h, size_t new_size) {
    if (!h) return -1;
    if (new_size <= h->capacity) {
        h->size = new_size;
        return 0;
    }
    uint64_t* new_data = (uint64_t*)realloc(h->data, new_size * sizeof(uint64_t));
    if (!new_data) return -1;
    if (new_size > h->size) {
        memset(new_data + h->size, 0, (new_size - h->size) * sizeof(uint64_t));
    }
    h->data = new_data;
    h->size = new_size;
    h->capacity = new_size;
    return 0;
}

int histeq_build_histogram(const uint8_t* pixels, size_t n, histeq_histogram_t* out_hist) {
    if (!pixels || !out_hist) return -1;
    if (histeq_histogram_resize(out_hist, HISTEQ_BINS) != 0) return -1;
    for (size_t i = 0; i < n; ++i) {
        ++out_hist->data[pixels[i]];
    }
    return 0;
}

/* LUT */

histeq_lut_t histeq_lut_create(void) {
    histeq_lut_t lut = { NULL, 0, 0 };
    return lut;
}

void histeq_lut_destroy(histeq_lut_t* lut) {
    if (lut && lut->data) {
        free(lut->data);
        lut->data = NULL;
        lut->size = 0;
        lut->capacity = 0;
    }
}

int histeq_lut_resize(histeq_lut_t* lut, size_t new_size) {
    if (!lut) return -1;
    if (new_size <= lut->capacity) {
        lut->size = new_size;
        return 0;
    }
    uint8_t* new_data = (uint8_t*)realloc(lut->data, new_size * sizeof(uint8_t));
    if (!new_data) return -1;
    lut->data = new_data;
    lut->size = new_size;
    lut->capacity = new_size;
    return 0;
}

int histeq_build_lut(const histeq_histogram_t* hist, size_t n, int max_level, histeq_lut_t* out_lut) {
    if (!hist || !out_lut) return -1;
    if (histeq_lut_resize(out_lut, HISTEQ_BINS) != 0) return -1;
    if (n == 0) {
        memset(out_lut->data, 0, HISTEQ_BINS);
        return 0;
    }
    const uint64_t max_level_u = (uint64_t)max_level;
    uint64_t cum = 0;
    for (int v = 0; v < HISTEQ_BINS; ++v) {
        cum += hist->data[v];
        out_lut->data[v] = (uint8_t)((cum * max_level_u) / n);
    }
    return 0;
}

/* Apply LUT */

void histeq_apply_lut(const uint8_t* in, uint8_t* out, size_t n, const histeq_lut_t* lut) {
    if (!in || !out || !lut) return;
    for (size_t i = 0; i < n; ++i) {
        out[i] = lut->data[in[i]];
    }
}

/* Utility */

uint64_t histeq_checksum(const uint8_t* pixels, size_t n) {
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        hash ^= (uint64_t)pixels[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

int histeq_compare(const uint8_t* a, const uint8_t* b, size_t n, int* max_diff) {
    if (!a || !b || !max_diff) return 0;
    int md = 0;
    for (size_t i = 0; i < n; ++i) {
        int delta = (int)a[i] - (int)b[i];
        int diff = delta > 0 ? delta : -delta;
        if (diff > md) md = diff;
    }
    *max_diff = md;
    return md == 0;
}

/* Image */

histeq_image_t histeq_image_create(void) {
    histeq_image_t img = { 0, 0, { NULL, 0, 0 } };
    return img;
}

void histeq_image_destroy(histeq_image_t* img) {
    if (img) {
        if (img->gray.data) {
            free(img->gray.data);
            img->gray.data = NULL;
        }
        img->gray.size = 0;
        img->gray.capacity = 0;
        img->width = 0;
        img->height = 0;
    }
}

int histeq_image_resize(histeq_image_t* img, int width, int height) {
    if (!img) return -1;
    if (width <= 0 || height <= 0) return -1;
    size_t pixels = (size_t)width * (size_t)height;
    if (pixels > img->gray.capacity) {
        uint8_t* new_data = (uint8_t*)realloc(img->gray.data, pixels * sizeof(uint8_t));
        if (!new_data) return -1;
        img->gray.data = new_data;
        img->gray.capacity = pixels;
    }
    img->width = width;
    img->height = height;
    img->gray.size = pixels;
    return 0;
}