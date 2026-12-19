// Histogram Equalization - MPI (needs stb_image.h and stb_image_write.h)
// Run with: mpiexec -n 16 hpc-project-mpi.exe
// One run tests 1, 2, 4, 8 and 16 processes (up to the number launched).

#include <mpi.h>
#include <stdio.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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

static bool fileExists(const char* path)
{
    FILE* file = fopen(path, "rb");
    if (file) {
        fclose(file);
        return true;
    }
    return false;
}

static std::string trimCopy(const std::string& s)
{
    const char* ws = " \t\r\n";
    size_t first = s.find_first_not_of(ws);
    if (first == std::string::npos)
        return "";
    size_t last = s.find_last_not_of(ws);
    return s.substr(first, last - first + 1);
}

// Basename without a trailing ".png" (MPI code appends ".png" itself)
static std::string normalizeName(const std::string& s)
{
    std::string name = trimCopy(s);
    if (name.size() >= 4) {
        std::string ext = name.substr(name.size() - 4);
        for (char& c : ext)
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (ext == ".png")
            name = name.substr(0, name.size() - 4);
    }
    return name;
}

static std::vector<std::string> splitCsv(const std::string& s)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = normalizeName(item);
        if (!item.empty())
            out.push_back(item);
    }
    return out;
}

static std::vector<std::string> readListFile(const char* path, bool& ok)
{
    std::vector<std::string> out;
    std::ifstream in(path);
    if (!in) {
        ok = false;
        return out;
    }
    std::string line;
    while (std::getline(in, line)) {
        line = trimCopy(line);
        if (!line.empty() && line[0] != '#') {
            std::string name = normalizeName(line);
            if (!name.empty())
                out.push_back(name);
        }
    }
    ok = true;
    return out;
}

static std::vector<int> parsePositiveInts(const std::string& s, bool& ok)
{
    std::vector<int> out;
    ok = true;
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string item = (comma == std::string::npos)
            ? s.substr(start)
            : s.substr(start, comma - start);
        item = trimCopy(item);
        if (!item.empty()) {
            char* end = nullptr;
            long value = std::strtol(item.c_str(), &end, 10);
            if (end == item.c_str() || *end != '\0' || value < 1) {
                ok = false;
                return {};
            }
            out.push_back(static_cast<int>(value));
        }
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    if (out.empty())
        ok = false;
    return out;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int worldRank, worldSize;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    // Defaults reproduce the original benchmark behaviour; optional flags
    // allow arbitrary input/output folders and an explicit image list.
    bool noSave = false;
    bool noOriginal = false;
    std::string inputDir;
    std::string outputDir;
    std::vector<std::string> names = {"moon", "clock_motion", "camera",
                                      "coins", "page", "test"};
    std::vector<int> processCounts = {1, 2, 4, 8, 16};
    int runs = RUNS;

    for (int i = 1; i < argc; i++) {
        const char* arg = argv[i];
        if (strcmp(arg, "--no-save") == 0) {
            noSave = true;
        } else if (strcmp(arg, "--no-original") == 0) {
            noOriginal = true;
        } else if (strcmp(arg, "--input-dir") == 0 && i + 1 < argc) {
            inputDir = argv[++i];
        } else if (strcmp(arg, "--output-dir") == 0 && i + 1 < argc) {
            outputDir = argv[++i];
        } else if (strcmp(arg, "--images") == 0 && i + 1 < argc) {
            names = splitCsv(argv[++i]);
            if (names.empty()) {
                if (worldRank == 0) printf("error: --images list is empty\n");
                MPI_Finalize();
                return 1;
            }
        } else if (strcmp(arg, "--list") == 0 && i + 1 < argc) {
            bool ok = false;
            names = readListFile(argv[++i], ok);
            if (!ok || names.empty()) {
                if (worldRank == 0)
                    printf("error: cannot read image list '%s'\n", argv[i]);
                MPI_Finalize();
                return 1;
            }
        } else if (strcmp(arg, "--procs") == 0 && i + 1 < argc) {
            bool ok = false;
            processCounts = parsePositiveInts(argv[++i], ok);
            if (!ok) {
                if (worldRank == 0)
                    printf("error: invalid --procs list '%s'\n", argv[i]);
                MPI_Finalize();
                return 1;
            }
        } else if (strcmp(arg, "--runs") == 0 && i + 1 < argc) {
            runs = atoi(argv[++i]);
            if (runs < 1) {
                if (worldRank == 0) printf("error: --runs must be >= 1\n");
                MPI_Finalize();
                return 1;
            }
        } else {
            if (worldRank == 0)
                printf("error: unknown or incomplete option '%s'\n", arg);
            MPI_Finalize();
            return 1;
        }
    }

    int processed = 0;

    for (size_t f = 0; f < names.size(); f++) {
        int dims[2] = {0, 0};
        unsigned char* image = NULL;
        unsigned char* output = NULL;
        std::string equalizedPath;

        // Rank 0 reads the image and converts it to grayscale
        if (worldRank == 0) {
            std::string inPath;
            std::string outDir;
            if (!inputDir.empty()) {
                inPath = inputDir + "/" + names[f] + ".png";
                outDir = outputDir.empty() ? "Data/Output" : outputDir;
            } else {
                std::string root = "Data";
                inPath = root + "/Input/" + names[f] + ".png";
                if (!fileExists(inPath.c_str())) {
                    root = "../Data";
                    inPath = root + "/Input/" + names[f] + ".png";
                }
                outDir = outputDir.empty() ? root + "/Output" : outputDir;
            }
            if (!outputDir.empty())
                outDir = outputDir;

            int width, height, channels;
            unsigned char* rgb = stbi_load(inPath.c_str(), &width, &height,
                                           &channels, 3);
            if (!rgb) {
                printf("Cannot read %s\n", inPath.c_str());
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
                printf("Image: %s.png\n", names[f].c_str());
                printf("Image dimensions: %d x %d\n", width, height);
                printf("Number of pixels: %d\n\n", total);

                makeDir(outDir.c_str()); // does nothing if it already exists
                if (!noSave && !noOriginal) {
                    std::string originalPath =
                        outDir + "/" + names[f] + "_original.png";
                    savePng(image, width, height, originalPath.c_str());
                }
                equalizedPath = outDir + "/" + names[f] + "_equalized.png";
                fflush(stdout);
            }
        }

        MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
        int numPixels = dims[0] * dims[1];
        if (numPixels == 0) continue;
        processed++;

        double singleTime = 0;

        for (int procs : processCounts) {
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
                for (int i = 0; i < runs; i++)
                    histogramEqualizationMPI(image, numPixels, output, local,
                        counts, displs, binCounts, binDispls, comm);
                double myMs = (MPI_Wtime() - start) * 1000.0 / runs;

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
            if (!noSave)
                savePng(output, dims[0], dims[1], equalizedPath.c_str());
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