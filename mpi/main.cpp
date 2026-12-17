// Histogram Equalization - MPI (needs stb_image.h and stb_image_write.h)
// Run with: mpiexec -n 16 hpc-project-mpi.exe
// One run tests 1, 2, 4, 8 and 16 processes (up to the number launched).

#include <mpi.h>
#include <stdio.h>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <direct.h>
static void napMs() { Sleep(1); }
static void makeDir(const char* path) { _mkdir(path); }
#else
#include <sys/stat.h>
#include <unistd.h>
static void napMs() { usleep(1000); }
static void makeDir(const char* path) { mkdir(path, 0755); }
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

const int NUM_BINS = 256;
const int RUNS = 200;

// Split 'total' items into 'size' nearly equal blocks
static void split(int total, int size, int* counts, int* displs)
{
    for (int i = 0, offset = 0; i < size; i++) {
        counts[i] = total / size + (i < total % size ? 1 : 0);
        displs[i] = offset;
        offset += counts[i];
    }
}

// image and output are only used on rank 0 of comm.
// Pixels are 1 byte each, so 4x less data is sent than with int.
static void histogramEqualizationMPI(const unsigned char* image, int numPixels,
                                     unsigned char* output,
                                     unsigned char* local,
                                     const int* counts, const int* displs,
                                     const int* binCounts,
                                     const int* binDispls, MPI_Comm comm)
{
    int rank;
    MPI_Comm_rank(comm, &rank);
    int n = counts[rank];

    MPI_Scatterv(image, counts, displs, MPI_UNSIGNED_CHAR,
                 local, n, MPI_UNSIGNED_CHAR, 0, comm);

    // Local histogram, then merge into the global one
    int localBins[NUM_BINS] = {0};
    int bins[NUM_BINS];
    for (int i = 0; i < n; i++)
        localBins[local[i]]++;
    MPI_Allreduce(localBins, bins, NUM_BINS, MPI_INT, MPI_SUM, comm);

    // Cumulative counts: each process handles its own block of bins
    int first = binDispls[rank];
    int binCount = binCounts[rank];
    int part[NUM_BINS];
    int running = 0;
    for (int i = 0; i < binCount; i++) {
        running += bins[first + i];
        part[i] = running;
    }

    // Offset = sum of the totals of all previous processes
    int offset = 0;
    MPI_Exscan(&running, &offset, 1, MPI_INT, MPI_SUM, comm);
    if (rank == 0) offset = 0; // MPI leaves it undefined on rank 0

    // Apply the offset, normalize and share the mapping
    unsigned char mappedPart[NUM_BINS];
    for (int i = 0; i < binCount; i++)
        mappedPart[i] = (unsigned char)(255LL * (part[i] + offset) / numPixels);
    unsigned char mapping[NUM_BINS];
    MPI_Allgatherv(mappedPart, binCount, MPI_UNSIGNED_CHAR, mapping,
                   binCounts, binDispls, MPI_UNSIGNED_CHAR, comm);

    // Remap the local pixels and collect them
    for (int i = 0; i < n; i++)
        local[i] = mapping[local[i]];
    MPI_Gatherv(local, n, MPI_UNSIGNED_CHAR,
                output, counts, displs, MPI_UNSIGNED_CHAR, 0, comm);
}

// Idle processes sleep here so they don't steal CPU time from the test
static void waitQuietly()
{
    MPI_Request request;
    int done = 0;
    MPI_Ibarrier(MPI_COMM_WORLD, &request);
    while (!done) {
        MPI_Test(&request, &done, MPI_STATUS_IGNORE);
        if (!done) napMs();
    }
}

static void savePng(const unsigned char* pixels, int width, int height,
                    const char* path)
{
    if (stbi_write_png(path, width, height, 1, pixels, width))
        printf("Saved %s\n", path);
    else
        printf("Cannot write %s\n", path);
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int worldRank, worldSize;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    const char* names[] = {"moon", "clock_motion", "camera",
                           "coins", "page", "test"};
    const int processCounts[] = {1, 2, 4, 8, 16};
    int processed = 0;

    for (int f = 0; f < 6; f++) {
        int dims[2] = {0, 0};
        unsigned char* image = NULL;
        unsigned char* output = NULL;
        char path[512];

        // Rank 0 reads the image and converts it to grayscale
        if (worldRank == 0) {
            const char* root = "Data";
            snprintf(path, sizeof(path), "%s/Input/%s.png", root, names[f]);
            FILE* file = fopen(path, "rb");
            if (file) {
                fclose(file);
            } else {
                root = "../Data";
                snprintf(path, sizeof(path), "%s/Input/%s.png", root, names[f]);
            }

            int width, height, channels;
            unsigned char* rgb = stbi_load(path, &width, &height, &channels, 3);
            if (!rgb) {
                printf("Cannot read %s\n", path);
            } else {
                dims[0] = width;
                dims[1] = height;
                int total = width * height;
                image = new unsigned char[total];
                output = new unsigned char[total];
                for (int i = 0; i < total; i++)
                    image[i] = (unsigned char)
                        ((rgb[3 * i] + rgb[3 * i + 1] + rgb[3 * i + 2]) / 3);
                stbi_image_free(rgb);

                printf("\n========================================\n");
                printf("Image: %s.png\n", names[f]);
                printf("Image dimensions: %d x %d\n", width, height);
                printf("Number of pixels: %d\n\n", total);

                snprintf(path, sizeof(path), "%s/Output", root);
                makeDir(path); // does nothing if it already exists
                snprintf(path, sizeof(path), "%s/Output/%s_original.png",
                         root, names[f]);
                savePng(image, width, height, path);
                snprintf(path, sizeof(path), "%s/Output/%s_equalized.png",
                         root, names[f]);
                fflush(stdout);
            }
        }

        MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
        int numPixels = dims[0] * dims[1];
        if (numPixels == 0) continue;
        processed++;

        double singleTime = 0;

        for (int t = 0; t < 5; t++) {
            int procs = processCounts[t];
            if (procs > worldSize) break;

            // Only the first 'procs' processes take part in this test
            MPI_Comm comm;
            MPI_Comm_split(MPI_COMM_WORLD,
                           worldRank < procs ? 0 : MPI_UNDEFINED,
                           worldRank, &comm);

            if (comm != MPI_COMM_NULL) {
                int* counts = new int[procs];
                int* displs = new int[procs];
                int* binCounts = new int[procs];
                int* binDispls = new int[procs];
                split(numPixels, procs, counts, displs);
                split(NUM_BINS, procs, binCounts, binDispls);
                unsigned char* local = new unsigned char[counts[worldRank]];

                // Warm-up before measuring execution time
                histogramEqualizationMPI(image, numPixels, output, local,
                    counts, displs, binCounts, binDispls, comm);

                MPI_Barrier(comm);
                double start = MPI_Wtime();
                for (int i = 0; i < RUNS; i++)
                    histogramEqualizationMPI(image, numPixels, output, local,
                        counts, displs, binCounts, binDispls, comm);
                double myMs = (MPI_Wtime() - start) * 1000.0 / RUNS;

                // Report the slowest process
                double elapsedMs = 0;
                MPI_Reduce(&myMs, &elapsedMs, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

                if (worldRank == 0) {
                    if (procs == 1) singleTime = elapsedMs;
                    double speedup = singleTime / elapsedMs;
                    printf("Processes: %d | Time: %g ms | Speedup: %g"
                           " | Efficiency: %g%%\n",
                           procs, elapsedMs, speedup, speedup / procs * 100.0);
                    fflush(stdout);
                }

                delete[] counts;
                delete[] displs;
                delete[] binCounts;
                delete[] binDispls;
                delete[] local;
                MPI_Comm_free(&comm);
            }
            waitQuietly();
        }

        if (worldRank == 0) {
            savePng(output, dims[0], dims[1], path);
            fflush(stdout);
            delete[] image;
            delete[] output;
        }
    }

    if (processed == 0 && worldRank == 0)
        printf("No input images found.\n");

    MPI_Finalize();
    return processed == 0 ? 1 : 0;
}