// main.cpp - the command line program. Two modes:
//
//   ./imgproc demo  [image-or-folder] [--out DIR]    run the filters on real images, save the results
//   ./imgproc bench [--quick] [--out FILE.csv]       CPU vs GPU timing over image sizes and batch sizes
//
// Everything is plain C++ here; the CUDA part is hidden behind gpu_filter() in gpu_filters.cu.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "filters.h"
#include "image.h"

namespace fs = std::filesystem;

// =========================================================================== demo
// For each image: grayscale -> blur -> sobel -> sobel_shared on the GPU, check each
// result against the CPU version, and save every result as a PNG.
static int run_demo(const std::string& input, const std::string& out_dir) {
    // 1) Collect the images to process (a file, a folder, or a built-in test picture).
    std::vector<std::string> names;
    std::vector<Image> images;
    if (input.empty()) {
        names.push_back("synthetic_1024");
        images.push_back(make_synthetic(1024));
    } else {
        std::vector<std::string> paths = fs::is_directory(input) ? list_images(input)
                                                                 : std::vector<std::string>{input};
        for (const std::string& p : paths) {
            Image img;
            if (!load_image(p, img)) continue;
            names.push_back(fs::path(p).stem().string());
            images.push_back(std::move(img));
        }
    }
    if (images.empty()) { fprintf(stderr, "no images to process\n"); return 1; }

    fs::create_directories(out_dir);
    gpu_init();
    printf("GPU: %s\n", gpu_name());
    printf("%-16s %-12s %9s %9s %9s %10s  %s\n", "image", "filter", "H2D(ms)", "kernel", "D2H(ms)", "CPU(ms)", "GPU==CPU?");

    // Warm-up on a tiny image so one-time CUDA start-up cost does not pollute the first timing.
    { Image tiny = make_synthetic(64); std::vector<u8> o(64 * 64); gpu_filter(GRAY, tiny.rgb.data(), o.data(), 64, 64); }

    int failures = 0;
    for (size_t k = 0; k < images.size(); k++) {
        const Image& img = images[k];
        const size_t npix = (size_t)img.w * img.h;
        std::vector<u8> gray(npix), gpu_out(npix), cpu_out(npix);

        for (int fi = 0; fi < NUM_FILTERS; fi++) {
            Filter f = (Filter)fi;
            const u8* in = (f == GRAY) ? img.rgb.data() : gray.data();   // blur/sobel read the gray image

            GpuTimes t = gpu_filter(f, in, gpu_out.data(), img.w, img.h);
            Timer cpu_timer;
            cpu_filter(f, in, cpu_out.data(), img.w, img.h);
            double cpu_ms = cpu_timer.ms();

            int diff = max_diff(gpu_out.data(), cpu_out.data(), npix);
            if (diff != 0) failures++;
            printf("%-16s %-12s %9.3f %9.3f %9.3f %10.3f  %s\n", names[k].c_str(), filter_name(f),
                   t.h2d, t.kernel, t.d2h, cpu_ms, diff == 0 ? "yes" : "NO (differs!)");

            save_gray_png(out_dir + "/" + names[k] + "_" + filter_name(f) + ".png", gpu_out.data(), img.w, img.h);
            if (f == GRAY) gray = gpu_out;   // keep the gray image for the next filters
        }
    }
    printf("\n%s. Output images are in %s/\n", failures == 0 ? "All GPU results match the CPU" : "MISMATCH FOUND",
           out_dir.c_str());
    gpu_cleanup();
    return failures == 0 ? 0 : 1;
}

// =========================================================================== bench
static double median(std::vector<double> v) {   // median is robust to the odd slow outlier run
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Batch = the same image processed N times in a row, each time with its own copy in / copy out.
// CPU timing is the slow part, so for big batches we time at most CPU_REPS_MAX images
// and scale up (CPU time grows linearly with the number of images).
static int run_bench(bool quick, const std::string& csv_path) {
    std::vector<int> sizes   = quick ? std::vector<int>{256, 1024} : std::vector<int>{256, 512, 1024, 2048, 4096};
    std::vector<int> batches = quick ? std::vector<int>{1, 10}     : std::vector<int>{1, 10, 50, 100};
    const int trials = quick ? 3 : 5;
    const int CPU_REPS_MAX = 3;

    fs::path parent = fs::path(csv_path).parent_path();
    if (!parent.empty()) fs::create_directories(parent);
    std::ofstream csv(csv_path);
    csv << "gpu,filter,size,batch,cpu_ms,h2d_ms,kernel_ms,d2h_ms,gpu_total_ms,speedup_kernel,speedup_total,max_diff\n";

    gpu_init();
    printf("GPU: %s | trials per point: %d (median reported)\n\n", gpu_name(), trials);
    printf("%-13s %5s %5s | %10s | %10s %9s | %8s %8s | diff\n", "filter", "size", "batch", "CPU(ms)", "GPU(ms)",
           "kernel", "sp.kern", "sp.total");

    int bad = 0;
    for (int size : sizes) {
        Image img = make_synthetic(size);
        const size_t npix = (size_t)size * size;
        std::vector<u8> gray(npix), gpu_out(npix), cpu_out(npix);
        cpu_filter(GRAY, img.rgb.data(), gray.data(), size, size);   // input for blur / sobel

        for (int fi = 0; fi < NUM_FILTERS; fi++) {
            Filter f = (Filter)fi;
            const u8* in = (f == GRAY) ? img.rgb.data() : gray.data();

            // Warm-up run (not timed) + correctness check against the CPU.
            gpu_filter(f, in, gpu_out.data(), size, size);
            cpu_filter(f, in, cpu_out.data(), size, size);
            int diff = max_diff(gpu_out.data(), cpu_out.data(), npix);
            if (diff != 0) bad++;

            for (int batch : batches) {
                int cpu_reps = std::min(batch, CPU_REPS_MAX);
                std::vector<double> cpu_t, h2d, ker, d2h;
                for (int t = 0; t < trials; t++) {
                    Timer timer;
                    for (int i = 0; i < cpu_reps; i++) cpu_filter(f, in, cpu_out.data(), size, size);
                    cpu_t.push_back(timer.ms() * batch / cpu_reps);

                    GpuTimes sum;
                    for (int i = 0; i < batch; i++) sum += gpu_filter(f, in, gpu_out.data(), size, size);
                    h2d.push_back(sum.h2d); ker.push_back(sum.kernel); d2h.push_back(sum.d2h);
                }
                double cpu = median(cpu_t), h = median(h2d), k = median(ker), d = median(d2h);
                double total = h + k + d;

                char row[512];
                snprintf(row, sizeof row, "\"%s\",%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%d\n", gpu_name(),
                         filter_name(f), size, batch, cpu, h, k, d, total, cpu / k, cpu / total, diff);
                csv << row;
                csv.flush();   // so a crash or Ctrl-C keeps what was measured so far
                printf("%-13s %5d %5d | %10.2f | %10.2f %9.2f | %7.1fx %7.1fx | %d\n", filter_name(f), size, batch,
                       cpu, total, k, cpu / k, cpu / total, diff);
            }
        }
    }
    printf("\n%s\nResults written to %s\n", bad == 0 ? "All GPU results match the CPU (max_diff = 0)."
                                                     : "WARNING: some GPU results differ from the CPU!",
           csv_path.c_str());
    gpu_cleanup();
    return bad == 0 ? 0 : 1;
}

// =========================================================================== command line
static void usage() {
    printf("Usage:\n"
           "  imgproc demo  [image-or-folder] [--out DIR]   (default: built-in test image, DIR=results/demo)\n"
           "  imgproc bench [--quick] [--out FILE.csv]      (default: results/benchmark.csv)\n");
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string mode = argv[1], input, out;
    bool quick = false;
    for (int i = 2; i < argc; i++) {
        if      (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--quick"))               quick = true;
        else if (argv[i][0] != '-')                         input = argv[i];
        else { usage(); return 1; }
    }
    if (mode == "demo")  return run_demo(input, out.empty() ? "results/demo" : out);
    if (mode == "bench") return run_bench(quick, out.empty() ? "results/benchmark.csv" : out);
    usage();
    return 1;
}
