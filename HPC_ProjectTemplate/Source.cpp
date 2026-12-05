#include <iostream>
#include <limits>
#include <vector>
#include <omp.h>

#using <System.dll>
#using <System.Drawing.dll>

using namespace System;
using namespace System::Drawing;
using namespace System::Drawing::Imaging;
using namespace System::IO;

// Compile the OpenMP function as native C++ within this C++/CLI file.
#pragma managed(push, off)

void histogram_equalization_omp(const int* image, int num_pixels, int* output)
{
    constexpr int num_bins = 256;
    int bins[num_bins] = {};
    int mapping[num_bins] = {};
    std::vector<int> thread_totals(omp_get_max_threads(), 0);

    // 1. Count intensities in private histograms, then merge them.
#pragma omp parallel
    {
        int local_bins[num_bins] = {};

#pragma omp for nowait
        for (int i = 0; i < num_pixels; ++i)
            ++local_bins[image[i]];

#pragma omp critical
        {
            for (int i = 0; i < num_bins; ++i)
                bins[i] += local_bins[i];
        }
    }

    // 2. Compute cumulative counts in parallel.
#pragma omp parallel
    {
        int id = omp_get_thread_num();
        int running_count = 0;

#pragma omp for schedule(static) nowait
        for (int i = 0; i < num_bins; ++i) {
            running_count += bins[i];
            mapping[i] = running_count;
        }

        thread_totals[id] = running_count;

        // Every thread needs the totals from the preceding threads.
#pragma omp barrier

        int offset = 0;
        for (int t = 0; t < id; ++t)
            offset += thread_totals[t];

        // Same schedule and bounds give each thread its original bins.
#pragma omp for schedule(static)
        for (int i = 0; i < num_bins; ++i) {
            int cumulative_count = mapping[i] + offset;
            mapping[i] = static_cast<int>(
                255LL * cumulative_count / num_pixels
                );
        }
    }

    // 3. Replace each input intensity with its equalized value.
#pragma omp parallel for
    for (int i = 0; i < num_pixels; ++i)
        output[i] = mapping[image[i]];
}

#pragma managed(pop)

void createImage(const int* pixels, int width, int height, String^ path)
{
    Bitmap bitmap(width, height);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int gray = pixels[y * width + x];
            bitmap.SetPixel(x, y, Color::FromArgb(gray, gray, gray));
        }
    }

    bitmap.Save(path, ImageFormat::Png);
    Console::WriteLine("Saved {0}", path);
}

int main()
{
    try {
        String^ input_path = Path::GetFullPath("../Data/Input/test.png");
        String^ output_dir = Path::GetFullPath("../Data/Output");

        if (!File::Exists(input_path)) {
            Console::Error->WriteLine("Input image not found: {0}", input_path);
            return 1;
        }

        Directory::CreateDirectory(output_dir);

        Bitmap source(input_path);
        int width = source.Width;
        int height = source.Height;

        long long pixel_count = static_cast<long long>(width) * height;
        if (pixel_count > (std::numeric_limits<int>::max)()) {
            Console::Error->WriteLine("Image is too large for integer indexing.");
            return 1;
        }

        int num_pixels = static_cast<int>(pixel_count);
        std::vector<int> image(num_pixels);
        std::vector<int> output(num_pixels);

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                Color pixel = source.GetPixel(x, y);
                image[y * width + x] = (pixel.R + pixel.G + pixel.B) / 3;
            }
        }

        createImage(image.data(), width, height,
            Path::Combine(output_dir, "outputRes1.png"));

        double start = omp_get_wtime();
        histogram_equalization_omp(image.data(), num_pixels, output.data());
        double elapsed_ms = (omp_get_wtime() - start) * 1000.0;

        createImage(output.data(), width, height,
            Path::Combine(output_dir, "outputRes2.png"));

        std::cout << "OpenMP histogram equalization: "
            << elapsed_ms << " ms\n";
        return 0;
    }
    catch (System::Exception^ ex) {
        Console::Error->WriteLine(ex->Message);
        return 1;
    }
}