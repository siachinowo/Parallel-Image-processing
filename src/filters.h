// filters.h - the whole interface between the CPU code, the GPU code and main.cpp.
//
// Only plain C++ is used here, so main.cpp and the CPU code never need CUDA headers.
#pragma once
#include <chrono>

typedef unsigned char u8;

// The four things we run and benchmark.
//   GRAY          : RGB image (3 bytes/pixel) -> gray image (1 byte/pixel)
//   BLUR          : 3x3 Gaussian blur, gray -> gray
//   SOBEL         : edge detection, gray -> gray, every thread reads global memory
//   SOBEL_SHARED  : same result as SOBEL, but threads share a tile in shared memory (the optimisation)
enum Filter { GRAY = 0, BLUR = 1, SOBEL = 2, SOBEL_SHARED = 3 };
const int NUM_FILTERS = 4;

inline const char* filter_name(Filter f) {
    static const char* names[NUM_FILTERS] = {"gray", "blur", "sobel", "sobel_shared"};
    return names[f];
}
// Bytes per pixel of the INPUT (the output is always 1 byte per pixel).
inline int filter_in_channels(Filter f) { return f == GRAY ? 3 : 1; }

// ---------------------------------------------------------------- CPU (cpu_filters.cpp)
// Plain sequential loops. This is both the speed baseline and the "correct answer".
void cpu_filter(Filter f, const u8* in, u8* out, int w, int h);

// ---------------------------------------------------------------- GPU (gpu_filters.cu)
// Time spent in each stage of one GPU run, in milliseconds.
struct GpuTimes {
    double h2d = 0;      // copy input  host   -> device
    double kernel = 0;   // the CUDA kernel itself
    double d2h = 0;      // copy output device -> host
    double total() const { return h2d + kernel + d2h; }
    GpuTimes& operator+=(const GpuTimes& o) { h2d += o.h2d; kernel += o.kernel; d2h += o.d2h; return *this; }
};

void gpu_init();             // call once at start (creates the CUDA context)
void gpu_cleanup();          // call once at the end
const char* gpu_name();      // e.g. "Tesla T4"

// One image: copy in -> kernel -> copy out. Device memory is allocated once and reused.
GpuTimes gpu_filter(Filter f, const u8* in, u8* out, int w, int h);

// ---------------------------------------------------------------- tiny CPU timer
struct Timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    void reset() { t0 = std::chrono::steady_clock::now(); }
    double ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};
