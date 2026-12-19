#include <iostream>
#include <limits>
#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <omp.h>

#using <System.dll>
#using <System.Drawing.dll>
#using <System.Windows.Forms.dll>

using namespace System::Windows::Forms;
using namespace System;
using namespace System::Drawing;
using namespace System::Drawing::Imaging;
using namespace System::IO;


#pragma managed(push, off)

void histogram_equalization_omp(const int* image, int num_pixels, int* output)
{
    const int num_bins = 256;
    int bins[num_bins] = {};
    int mapping[num_bins] = {};
    std::vector<int> thread_totals(omp_get_max_threads(), 0);

#pragma omp parallel
    {

        int local_bins[num_bins] = {};
        int id = omp_get_thread_num();
        int running_count = 0;

        // Compute histogram in parallel
#pragma omp for nowait
        for (int i = 0; i < num_pixels; i++)
            local_bins[image[i]]++;

        // Merge local histograms into global histogram
#pragma omp critical
        {
            for (int i = 0; i < num_bins; i++)
                bins[i] += local_bins[i];
        }

        // Wait until all threads finish merging their local histograms
#pragma omp barrier

        // Compute cumulative probabilities in parallel
        // Each thread computes its own cumulative count for its portion of the bins
        // Each thread has its own local running count, which is then stored in the global mapping array
#pragma omp for schedule(static) nowait
        for (int i = 0; i < num_bins; i++) {
            running_count += bins[i];
            mapping[i] = running_count;
        }

        // Store the final cumulative count for this thread in the thread_totals array
        thread_totals[id] = running_count;

        // Wait until all threads store their cumulative counts
#pragma omp barrier

        // Each thread calculates its local offset based on the cumulative counts of all previous threads
        int offset = 0;
        for (int t = 0; t < id; t++)
            offset += thread_totals[t];

        // Apply the offset to the mapping array to get the final cumulative counts
        // Normalize the cumulative counts to get the new pixel intensities
#pragma omp for schedule(static)
        for (int i = 0; i < num_bins; i++) {
            int cumulative_count = mapping[i] + offset;
            mapping[i] = static_cast<int>(
                255LL * cumulative_count / num_pixels
                );
        }

        // Apply the new mapping to each pixel in parallel
#pragma omp for nowait
        for (int i = 0; i < num_pixels; i++)
            output[i] = mapping[image[i]];
    }
}
#pragma managed(pop)

static std::string trim_copy(const std::string& s)
{
    const char* ws = " \t\r\n";
    size_t first = s.find_first_not_of(ws);
    if (first == std::string::npos)
        return "";
    size_t last = s.find_last_not_of(ws);
    return s.substr(first, last - first + 1);
}

static std::vector<std::string> split_csv(const std::string& s)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        item = trim_copy(item);
        if (!item.empty())
            out.push_back(item);
    }
    return out;
}

static std::vector<std::string> read_list_file(const char* path, bool& ok)
{
    std::vector<std::string> out;
    std::ifstream in(path);
    if (!in)
    {
        ok = false;
        return out;
    }
    std::string line;
    while (std::getline(in, line))
    {
        line = trim_copy(line);
        if (!line.empty() && line[0] != '#')
            out.push_back(line);
    }
    ok = true;
    return out;
}

static std::vector<int> parse_positive_ints(const std::string& s, bool& ok)
{
    std::vector<int> out;
    ok = true;
    for (const std::string& item : split_csv(s))
    {
        char* end = nullptr;
        long value = std::strtol(item.c_str(), &end, 10);
        if (end == item.c_str() || *end != '\0' || value < 1)
        {
            ok = false;
            return {};
        }
        out.push_back(static_cast<int>(value));
    }
    if (out.empty())
        ok = false;
    return out;
}

void createImage(const int* pixels, int width, int height, String^ path)
{
    Bitmap bitmap(width, height);


    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int gray = pixels[y * width + x];
            bitmap.SetPixel(x, y, Color::FromArgb(gray, gray, gray));
        }
    }

    bitmap.Save(path, ImageFormat::Png);
    Console::WriteLine("Saved {0}", path);
}

[STAThread]
int main(int argc, char** argv)
{
    // Defaults reproduce the original benchmark behaviour; optional flags
    // allow arbitrary input/output folders and an explicit image list.
    bool no_gui = false;
    bool no_save = false;
    bool no_original = false;
    std::string input_dir_arg = "../Data/Input";
    std::string output_dir_arg = "../Data/Output";
    std::vector<std::string> filenames = {
        "moon.png",
        "clock_motion.png",
        "camera.png",
        "coins.png",
        "page.png",
        "test.png"
    };
    std::vector<int> thread_counts = { 1, 2, 4, 8, 16 };
    int runs = 20;

    for (int i = 1; i < argc; i++)
    {
        const char* arg = argv[i];
        if (strcmp(arg, "--no-gui") == 0)
        {
            no_gui = true;
        }
        else if (strcmp(arg, "--no-save") == 0)
        {
            no_save = true;
        }
        else if (strcmp(arg, "--no-original") == 0)
        {
            no_original = true;
        }
        else if (strcmp(arg, "--input-dir") == 0 && i + 1 < argc)
        {
            input_dir_arg = argv[++i];
        }
        else if (strcmp(arg, "--output-dir") == 0 && i + 1 < argc)
        {
            output_dir_arg = argv[++i];
        }
        else if (strcmp(arg, "--images") == 0 && i + 1 < argc)
        {
            filenames = split_csv(argv[++i]);
            if (filenames.empty())
            {
                fprintf(stderr, "error: --images list is empty\n");
                return 1;
            }
        }
        else if (strcmp(arg, "--list") == 0 && i + 1 < argc)
        {
            bool ok = false;
            filenames = read_list_file(argv[++i], ok);
            if (!ok || filenames.empty())
            {
                fprintf(stderr, "error: cannot read image list '%s'\n", argv[i]);
                return 1;
            }
        }
        else if (strcmp(arg, "--threads") == 0 && i + 1 < argc)
        {
            bool ok = false;
            thread_counts = parse_positive_ints(argv[++i], ok);
            if (!ok)
            {
                fprintf(stderr, "error: invalid --threads list '%s'\n", argv[i]);
                return 1;
            }
        }
        else if (strcmp(arg, "--runs") == 0 && i + 1 < argc)
        {
            runs = atoi(argv[++i]);
            if (runs < 1)
            {
                fprintf(stderr, "error: --runs must be >= 1\n");
                return 1;
            }
        }
        else
        {
            fprintf(stderr, "error: unknown or incomplete option '%s'\n", arg);
            return 1;
        }
    }

    int processed = 0;

    try {
        String^ input_dir = Path::GetFullPath(gcnew String(input_dir_arg.c_str()));
        String^ output_dir = Path::GetFullPath(gcnew String(output_dir_arg.c_str()));

        Directory::CreateDirectory(output_dir);

        // Disable dynamic adjustment of the number of threads
        omp_set_dynamic(0);

        Form^ form = nullptr;
        TabControl^ tabs = nullptr;

        if (!no_gui) {
            // Create a window to display all images
            Application::EnableVisualStyles();

            form = gcnew Form();
            form->Text = "Histogram Equalization - OpenMP";
            form->ClientSize = System::Drawing::Size(1200, 650);
            form->StartPosition = FormStartPosition::CenterScreen;
            form->BackColor = Color::White;

            // Create a separate tab for each image
            tabs = gcnew TabControl();
            tabs->Dock = DockStyle::Fill;
            form->Controls->Add(tabs);
        }

        // Process each image
        for (const std::string& filename_std : filenames)
        {
            String^ filename = gcnew String(filename_std.c_str());
            String^ input_path = Path::Combine(input_dir, filename);

            if (!File::Exists(input_path)) {
                Console::WriteLine("Image not found: {0}", input_path);
                continue;
            }

            String^ name = Path::GetFileNameWithoutExtension(filename);

            Bitmap source(input_path);
            int width = source.Width;
            int height = source.Height;

            long long pixel_count = static_cast<long long>(width) * height;

            if (pixel_count > (std::numeric_limits<int>::max)()) {
                Console::Error->WriteLine("Image is too large.");
                continue;
            }

            int num_pixels = static_cast<int>(pixel_count);
            std::vector<int> image(num_pixels);
            std::vector<int> output(num_pixels);

            // Read the image and convert it to grayscale
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    Color pixel = source.GetPixel(x, y);
                    image[y * width + x] =
                        (pixel.R + pixel.G + pixel.B) / 3;
                }
            }

            String^ original_path = Path::Combine(
                output_dir, name + "_original.png");

            String^ equalized_path = Path::Combine(
                output_dir, name + "_equalized.png");

            // Save the original grayscale image
            if (!no_save && !no_original)
                createImage(image.data(), width, height, original_path);

            Console::WriteLine("\n========================================");
            Console::WriteLine("Image: {0}", filename);

            // std::endl (not "\n") flushes each line: the .NET Console
            // writes above are flushed immediately, so without this the
            // buffered std::cout lines would arrive out of order when
            // stdout is redirected to a pipe or file.
            std::cout << "Image dimensions: "
                << width << " x " << height << std::endl;

            std::cout << "Number of pixels: "
                << num_pixels << std::endl << std::endl;

            double single_thread_time = 0;

            // Test different numbers of threads
            for (int threads : thread_counts)
            {
                omp_set_num_threads(threads);

                // Warm-up before measuring execution time
                histogram_equalization_omp(
                    image.data(), num_pixels, output.data());

                double start = omp_get_wtime();

                // Run the algorithm multiple times
                for (int i = 0; i < runs; i++)
                    histogram_equalization_omp(
                        image.data(), num_pixels, output.data());

                // Calculate the average execution time
                double elapsed_ms =
                    (omp_get_wtime() - start) * 1000.0 / runs;

                // Store the single-thread execution time
                if (threads == 1)
                    single_thread_time = elapsed_ms;

                // Calculate speedup and parallel efficiency
                double speedup = single_thread_time / elapsed_ms;
                double efficiency = (speedup / threads) * 100.0;

                std::cout << "Threads: " << threads
                    << " | Time: " << elapsed_ms << " ms"
                    << " | Speedup: " << speedup
                    << " | Efficiency: " << efficiency << "%" << std::endl;
            }

            // Save the equalized image
            if (!no_save)
                createImage(output.data(), width, height, equalized_path);

            processed++;

            if (no_gui)
                continue;

            // Create a new tab for the current image
            TabPage^ tab = gcnew TabPage(name);
            tab->BackColor = Color::White;

            // Divide the tab into two equal columns
            TableLayoutPanel^ layout = gcnew TableLayoutPanel();
            layout->Dock = DockStyle::Fill;
            layout->ColumnCount = 2;
            layout->RowCount = 2;

            layout->ColumnStyles->Add(
                gcnew ColumnStyle(SizeType::Percent, 50.0f));

            layout->ColumnStyles->Add(
                gcnew ColumnStyle(SizeType::Percent, 50.0f));

            layout->RowStyles->Add(
                gcnew RowStyle(SizeType::Absolute, 50.0f));

            layout->RowStyles->Add(
                gcnew RowStyle(SizeType::Percent, 100.0f));

            // Create a label for the original image
            Label^ original_label = gcnew Label();
            original_label->Text = "Original Grayscale Image";
            original_label->Dock = DockStyle::Fill;
            original_label->TextAlign = ContentAlignment::MiddleCenter;
            original_label->Font = gcnew System::Drawing::Font(
                "Arial", 14, FontStyle::Bold);

            // Create a label for the equalized image
            Label^ equalized_label = gcnew Label();
            equalized_label->Text = "Equalized Image";
            equalized_label->Dock = DockStyle::Fill;
            equalized_label->TextAlign = ContentAlignment::MiddleCenter;
            equalized_label->Font = gcnew System::Drawing::Font(
                "Arial", 14, FontStyle::Bold);

            // Display the original image
            PictureBox^ original_box = gcnew PictureBox();
            original_box->Image = Image::FromFile(original_path);
            original_box->SizeMode = PictureBoxSizeMode::Zoom;
            original_box->Dock = DockStyle::Fill;

            // Display the equalized image
            PictureBox^ equalized_box = gcnew PictureBox();
            equalized_box->Image = Image::FromFile(equalized_path);
            equalized_box->SizeMode = PictureBoxSizeMode::Zoom;
            equalized_box->Dock = DockStyle::Fill;

            // Add the labels and images to the layout
            layout->Controls->Add(original_label, 0, 0);
            layout->Controls->Add(equalized_label, 1, 0);
            layout->Controls->Add(original_box, 0, 1);
            layout->Controls->Add(equalized_box, 1, 1);

            tab->Controls->Add(layout);
            tabs->TabPages->Add(tab);
        }

        // Check if any images were successfully processed
        if (processed == 0) {
            Console::Error->WriteLine("No input images found.");
            return 1;
        }

        // Display all images
        if (!no_gui)
            Application::Run(form);

        return 0;
    }
    catch (System::Exception^ ex) {
        Console::Error->WriteLine(ex->Message);
        return 1;
    }
}