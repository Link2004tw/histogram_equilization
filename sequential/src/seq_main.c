#include "histeq_common.h"
#include "image_io.h"
#include "timer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char* input;
    const char* output;
    const char* compare_path;
    const char* csv_path;
    const char* dump_gray_path;
    int max_level;
    int repeat;
    int quiet;
    int help;
} options_t;

static void print_usage(const char* program) {
    printf("Usage: %s <input> <output> [--max-level N] [--repeat R] [--compare ref]\n"
           "       [--csv file] [--dump-gray file] [--quiet]\n\n"
           "  input, output   image paths; .png and .pgm are supported\n"
           "  --max-level N   highest output intensity (1..255, default 255)\n"
           "  --repeat R      run the computation R times and report the mean\n"
           "  --compare ref   compare the result with another image\n"
           "  --csv file      append a row of timings to a CSV file\n"
           "  --dump-gray f   save the loaded 8-bit grayscale input as PGM\n"
           "  --quiet         only print the machine-readable RESULT line\n",
           program);
}

static int parse_int(const char* text, int* out_value) {
    char* endptr = NULL;
    long val = strtol(text, &endptr, 10);
    if (endptr == text || *endptr != '\0') return 0;
    *out_value = (int)val;
    return 1;
}

static int parse_args(int argc, char** argv, options_t* opt) {
    const char* positional[2] = { NULL, NULL };
    int pos_count = 0;

    opt->input = NULL;
    opt->output = NULL;
    opt->compare_path = NULL;
    opt->csv_path = NULL;
    opt->dump_gray_path = NULL;
    opt->max_level = 255;
    opt->repeat = 1;
    opt->quiet = 0;
    opt->help = 0;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            opt->help = 1;
            return 1;
        }

        if (strcmp(arg, "--quiet") == 0) {
            opt->quiet = 1;
            continue;
        }

        if (strcmp(arg, "--max-level") == 0 || strcmp(arg, "--repeat") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: missing value for %s\n", arg);
                return 0;
            }
            int parsed = 0;
            if (!parse_int(argv[i + 1], &parsed)) {
                fprintf(stderr, "error: invalid integer for %s: '%s'\n", arg, argv[i + 1]);
                return 0;
            }
            ++i;
            if (strcmp(arg, "--max-level") == 0) {
                opt->max_level = parsed;
            } else {
                opt->repeat = parsed;
            }
            continue;
        }

        if (strcmp(arg, "--compare") == 0 || strcmp(arg, "--csv") == 0 || strcmp(arg, "--dump-gray") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: missing value for %s\n", arg);
                return 0;
            }
            const char* value = argv[++i];
            if (strcmp(arg, "--compare") == 0) {
                opt->compare_path = value;
            } else if (strcmp(arg, "--csv") == 0) {
                opt->csv_path = value;
            } else {
                opt->dump_gray_path = value;
            }
            continue;
        }

        if (arg[0] == '-' && arg[1] != '\0') {
            fprintf(stderr, "error: unknown option '%s'\n", arg);
            return 0;
        }

        if (pos_count < 2) {
            positional[pos_count++] = arg;
        } else {
            fprintf(stderr, "error: too many positional arguments\n");
            return 0;
        }
    }

    if (pos_count != 2) {
        fprintf(stderr, "error: expected <input> and <output>, got %d positional argument(s)\n", pos_count);
        print_usage(argv[0]);
        return 0;
    }

    opt->input = positional[0];
    opt->output = positional[1];

    if (opt->max_level < 1 || opt->max_level > 255) {
        fprintf(stderr, "error: --max-level must be between 1 and 255\n");
        return 0;
    }

    if (opt->repeat < 1 || opt->repeat > 1000) {
        fprintf(stderr, "error: --repeat must be between 1 and 1000\n");
        return 0;
    }

    return 1;
}

static void quote_csv(const char* text, char* out, size_t out_size) {
    size_t len = strlen(text);
    size_t pos = 0;
    if (pos < out_size - 1) out[pos++] = '"';
    for (size_t i = 0; i < len && pos < out_size - 1; ++i) {
        if (text[i] == '"') {
            if (pos + 1 < out_size - 1) {
                out[pos++] = '"';
                out[pos++] = '"';
            }
        } else {
            out[pos++] = text[i];
        }
    }
    if (pos < out_size - 1) out[pos++] = '"';
    out[pos] = '\0';
}

static int append_csv(const options_t* opt, const histeq_image_t* image, int max_level,
                      double compute_mean_ms, double compute_min_ms,
                      double total_ms, uint64_t checksum) {
    int needs_header = 1;
    FILE* probe = fopen(opt->csv_path, "rb");
    if (probe) {
        if (fseek(probe, 0, SEEK_END) == 0) {
            needs_header = (ftell(probe) == 0);
        }
        fclose(probe);
    }

    FILE* file = fopen(opt->csv_path, "ab");
    if (!file) return 0;

    int ok = 1;
    if (needs_header) {
        ok = fputs("version,image,width,height,pixels,workers,max_level,"
                   "repeats,compute_ms_mean,compute_ms_min,total_ms,checksum\n", file) >= 0;
    }

    char times[128];
    snprintf(times, sizeof(times), "%.4f,%.4f,%.4f", compute_mean_ms, compute_min_ms, total_ms);
    char checksum_text[32];
    snprintf(checksum_text, sizeof(checksum_text), "0x%016llx", (unsigned long long)checksum);

    char quoted_input[1024];
    quote_csv(opt->input, quoted_input, sizeof(quoted_input));

    char row[2048];
    snprintf(row, sizeof(row),
             "seq,%s,%d,%d,%zu,1,%d,%d,%s,%s\n",
             quoted_input,
             image->width, image->height, image->gray.size,
             max_level, opt->repeat,
             times, checksum_text);

    ok = ok && fputs(row, file) >= 0 && fputc('\n', file) != EOF;
    if (fclose(file) != 0) ok = 0;
    return ok;
}

int main(int argc, char** argv) {
    options_t opt;
    if (!parse_args(argc, argv, &opt)) {
        return 1;
    }

    if (opt.help) return 0;

    timer_t timer;
    timer_start(&timer);
    histeq_image_t input = histeq_image_create();
    int load_result = image_io_load_gray(opt.input, &input);
    double load_ms = timer_elapsed_ms(&timer);
    if (load_result != 0) {
        fprintf(stderr, "error: failed to load image (code %d)\n", load_result);
        histeq_image_destroy(&input);
        return 1;
    }
    if (input.gray.size == 0) {
        fprintf(stderr, "error: input image is empty\n");
        histeq_image_destroy(&input);
        return 1;
    }

    if (opt.dump_gray_path) {
        image_io_save_gray(opt.dump_gray_path, &input);
    }

    histeq_image_t output = histeq_image_create();
    if (histeq_image_resize(&output, input.width, input.height) != 0) {
        fprintf(stderr, "error: failed to allocate output image\n");
        histeq_image_destroy(&input);
        return 1;
    }

    double compute_sum = 0.0;
    double compute_min = 0.0;

    for (int run = 0; run < opt.repeat; ++run) {
        timer_start(&timer);

        histeq_histogram_t hist = histeq_histogram_create();
        histeq_build_histogram(input.gray.data, input.gray.size, &hist);

        histeq_lut_t lut = histeq_lut_create();
        histeq_build_lut(&hist, input.gray.size, opt.max_level, &lut);

        histeq_apply_lut(input.gray.data, output.gray.data, input.gray.size, &lut);

        double t = timer_elapsed_ms(&timer);
        compute_sum += t;
        if (run == 0 || t < compute_min) compute_min = t;

        histeq_histogram_destroy(&hist);
        histeq_lut_destroy(&lut);
    }

    double compute_mean = compute_sum / opt.repeat;

    timer_start(&timer);
    int save_result = image_io_save_gray(opt.output, &output);
    double save_ms = timer_elapsed_ms(&timer);

    if (save_result != 0) {
        fprintf(stderr, "error: failed to save image (code %d)\n", save_result);
        histeq_image_destroy(&input);
        histeq_image_destroy(&output);
        return 1;
    }

    double total_ms = load_ms + compute_mean + save_ms;
    uint64_t output_checksum = histeq_checksum(output.gray.data, output.gray.size);

    int compared_ok = 1;
    int compared_max_diff = 0;
    if (opt.compare_path) {
        histeq_image_t reference = histeq_image_create();
        int ref_result = image_io_load_gray(opt.compare_path, &reference);
        if (ref_result != 0 || reference.width != output.width || reference.height != output.height) {
            fprintf(stderr, "error: reference image has different dimensions or failed to load\n");
            histeq_image_destroy(&reference);
            histeq_image_destroy(&input);
            histeq_image_destroy(&output);
            return 1;
        }
        compared_ok = histeq_compare(output.gray.data, reference.gray.data, output.gray.size, &compared_max_diff);
        histeq_image_destroy(&reference);
    }

    if (!opt.quiet) {
        char checksum_text[32];
        snprintf(checksum_text, sizeof(checksum_text), "0x%016llx", (unsigned long long)output_checksum);
        printf("image    : %s (%dx%d, %zu pixels)\n", opt.input, input.width, input.height, input.gray.size);
        printf("output   : %s\n", opt.output);
        printf("max level: %d\n", opt.max_level);
        printf("repeats  : %d\n", opt.repeat);
        printf("compute  : %g ms (mean), %g ms (min)\n", compute_mean, compute_min);
        printf("total    : %g ms (load %g + compute %g + save %g)\n", total_ms, load_ms, compute_mean, save_ms);
        printf("checksum : %s\n", checksum_text);
        if (opt.compare_path) {
            printf("compare  : %s -> %s (max diff %d)\n", opt.compare_path, compared_ok ? "MATCH" : "MISMATCH", compared_max_diff);
        }
    }

    printf("RESULT,version=seq,width=%d,height=%d,pixels=%zu,workers=1,"
           "max_level=%d,repeats=%d,compute_ms=%.4f,compute_ms_min=%.4f,"
           "total_ms=%.4f,checksum=0x%016llx\n",
           input.width, input.height, input.gray.size, opt.max_level,
           opt.repeat, compute_mean, compute_min, total_ms,
           (unsigned long long)output_checksum);

    if (opt.csv_path) {
        if (!append_csv(&opt, &input, opt.max_level, compute_mean, compute_min, total_ms, output_checksum)) {
            fprintf(stderr, "error: cannot write CSV file\n");
            histeq_image_destroy(&input);
            histeq_image_destroy(&output);
            return 1;
        }
    }

    histeq_image_destroy(&input);
    histeq_image_destroy(&output);
    return compared_ok ? 0 : 2;
}