#include "image_io.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static const char* get_extension(const char* path) {
    const char* dot = strrchr(path, '.');
    return dot ? dot : "";
}

static int extension_equals(const char* path, const char* ext) {
    const char* path_ext = get_extension(path);
    while (*path_ext && *ext) {
        char pc = *path_ext;
        char ec = *ext;
        if (pc >= 'A' && pc <= 'Z') pc = pc - 'A' + 'a';
        if (ec >= 'A' && ec <= 'Z') ec = ec - 'A' + 'a';
        if (pc != ec) return 0;
        ++path_ext;
        ++ext;
    }
    return *path_ext == *ext;
}

static int is_space(int c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static int read_token(FILE* in, char* buffer, size_t buffer_size) {
    int c = fgetc(in);
    while (c != EOF) {
        if (is_space(c)) {
            c = fgetc(in);
        } else if (c == '#') {
            while (c != EOF && c != '\n') {
                c = fgetc(in);
            }
        } else {
            break;
        }
    }

    size_t i = 0;
    while (c != EOF && !is_space(c) && i + 1 < buffer_size) {
        buffer[i++] = (char)c;
        c = fgetc(in);
    }
    buffer[i] = '\0';
    return (int)i;
}

static int load_pgm(const char* path, histeq_image_t* out_image) {
    FILE* in = fopen(path, "rb");
    if (!in) return -1;

    char token[256];
    read_token(in, token, sizeof(token));
    if (strcmp(token, "P5") != 0) {
        fclose(in);
        return -2;
    }

    char width_token[256], height_token[256], maxval_token[256];
    read_token(in, width_token, sizeof(width_token));
    read_token(in, height_token, sizeof(height_token));
    read_token(in, maxval_token, sizeof(maxval_token));

    if (width_token[0] == '\0' || height_token[0] == '\0' || maxval_token[0] == '\0') {
        fclose(in);
        return -3;
    }

    if (strcmp(maxval_token, "255") != 0) {
        fclose(in);
        return -4;
    }

    int width = atoi(width_token);
    int height = atoi(height_token);
    if (width <= 0 || height <= 0) {
        fclose(in);
        return -5;
    }

    if (histeq_image_resize(out_image, width, height) != 0) {
        fclose(in);
        return -6;
    }

    size_t bytes_read = fread(out_image->gray.data, 1, out_image->gray.size, in);
    fclose(in);

    if (bytes_read != out_image->gray.size) {
        return -7;
    }

    return 0;
}

int image_io_load_gray(const char* path, histeq_image_t* out_image) {
    if (!path || !out_image) return -1;

    if (extension_equals(path, ".pgm")) {
        return load_pgm(path, out_image);
    }

    int width = 0, height = 0, channels = 0;
    /* Load RGB and convert with (R+G+B)/3, the same formula the OpenMP and
     * MPI versions use, so all three produce identical output. (stb's
     * 1-channel load would apply a different luma formula instead.) */
    unsigned char* data = stbi_load(path, &width, &height, &channels, 3);
    if (!data) return -2;

    if (width <= 0 || height <= 0) {
        stbi_image_free(data);
        return -3;
    }

    if (histeq_image_resize(out_image, width, height) != 0) {
        stbi_image_free(data);
        return -4;
    }

    size_t pixels = (size_t)width * (size_t)height;
    for (size_t i = 0; i < pixels; ++i) {
        out_image->gray.data[i] = (uint8_t)
            ((data[3 * i] + data[3 * i + 1] + data[3 * i + 2]) / 3);
    }
    stbi_image_free(data);
    return 0;
}

static int write_pgm(const char* path, const histeq_image_t* image) {
    FILE* out = fopen(path, "wb");
    if (!out) return -1;

    fprintf(out, "P5\n%d %d\n255\n", image->width, image->height);
    size_t written = fwrite(image->gray.data, 1, image->gray.size, out);
    int result = fclose(out);
    if (written != image->gray.size || result != 0) return -2;
    return 0;
}

int image_io_save_gray(const char* path, const histeq_image_t* image) {
    if (!path || !image) return -1;
    if (image->width <= 0 || image->height <= 0) return -2;

    if (extension_equals(path, ".pgm") || strcmp(get_extension(path), "") == 0) {
        return write_pgm(path, image);
    }

    if (extension_equals(path, ".png")) {
        int ok = stbi_write_png(path, image->width, image->height, 1,
                                image->gray.data, image->width);
        return ok ? 0 : -3;
    }

    return -4;
}

int image_io_write_pgm(const char* path, const histeq_image_t* image) {
    return write_pgm(path, image);
}