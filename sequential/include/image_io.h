#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include "histeq_common.h"

#ifdef __cplusplus
extern "C" {
#endif

int image_io_load_gray(const char* path, histeq_image_t* out_image);
int image_io_save_gray(const char* path, const histeq_image_t* image);
int image_io_write_pgm(const char* path, const histeq_image_t* image);

#ifdef __cplusplus
}
#endif

#endif