// gpu_filters.cu - ALL the CUDA code lives in this one file.
//
// Idea: one GPU thread computes ONE output pixel.
//   * Threads are grouped in 16x16 blocks, blocks are laid out in a 2D grid that covers the image.
//   * The maths is identical to cpu_filters.cpp (integers, clamped borders), so results match exactly.
#include "filters.h"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Wrap every CUDA call: if it fails, say where and why, then stop.
#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err_ = (call);                                                    \
        if (err_ != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,          \
                    cudaGetErrorString(err_));                                        \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define TILE 16   // block is TILE x TILE threads (the shared-memory kernel REQUIRES exactly this)

__device__ int clamp_int(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Combine the 8 neighbours of a pixel into one Sobel edge value (centre pixel has weight 0).
// Shared by both Sobel kernels so they cannot disagree.
__device__ u8 sobel_value(int tl, int t, int tr, int l, int r, int bl, int b, int br) {
    int gx = (tr + 2 * r + br) - (tl + 2 * l + bl);
    int gy = (bl + 2 * b + br) - (tl + 2 * t + tr);
    int m = abs(gx) + abs(gy);
    return (u8)(m > 255 ? 255 : m);
}

// ------------------------------------------------------------------ Kernel 1: grayscale
__global__ void gray_kernel(const u8* in, u8* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's column
    int y = blockIdx.y * blockDim.y + threadIdx.y;   // this thread's row
    if (x >= w || y >= h) return;                    // the grid is rounded up, extra threads do nothing

    int i = y * w + x;
    out[i] = (u8)((299 * in[3 * i] + 587 * in[3 * i + 1] + 114 * in[3 * i + 2] + 500) / 1000);
}

// ------------------------------------------------------------------ Kernel 2: 3x3 blur
__global__ void blur_kernel(const u8* in, u8* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int k[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
            sum += k[dy + 1][dx + 1] * in[clamp_int(y + dy, 0, h - 1) * w + clamp_int(x + dx, 0, w - 1)];
    out[y * w + x] = (u8)((sum + 8) / 16);
}

// ------------------------------------------------------------------ Kernel 3: Sobel (global memory)
// Every thread reads its 8 neighbours straight from global memory, so each input
// pixel gets read about 8 times by 8 different threads.
__global__ void sobel_kernel(const u8* in, u8* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int xl = clamp_int(x - 1, 0, w - 1), xr = clamp_int(x + 1, 0, w - 1);
    int yu = clamp_int(y - 1, 0, h - 1), yd = clamp_int(y + 1, 0, h - 1);
    out[y * w + x] = sobel_value(in[yu * w + xl], in[yu * w + x], in[yu * w + xr],
                                 in[y  * w + xl],                 in[y  * w + xr],
                                 in[yd * w + xl], in[yd * w + x], in[yd * w + xr]);
}

// ------------------------------------------------------------------ Kernel 4: Sobel (shared memory tile)
// A 16x16 block needs an 18x18 patch of input (its own pixels + a 1-pixel border, the "halo").
// The block copies that patch into fast shared memory ONCE, waits for everyone, then every
// thread reads its neighbours from shared memory instead of global memory.
__global__ void sobel_shared_kernel(const u8* in, u8* out, int w, int h) {
    __shared__ u8 tile[TILE + 2][TILE + 2];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    // 256 threads must fill 18*18 = 324 slots, so some threads load two pixels.
    int tid = threadIdx.y * TILE + threadIdx.x;
    for (int i = tid; i < (TILE + 2) * (TILE + 2); i += TILE * TILE) {
        int ty = i / (TILE + 2), tx = i % (TILE + 2);
        int gx = clamp_int(blockIdx.x * TILE - 1 + tx, 0, w - 1);   // clamp = same border rule as the CPU
        int gy = clamp_int(blockIdx.y * TILE - 1 + ty, 0, h - 1);
        tile[ty][tx] = in[gy * w + gx];
    }
    __syncthreads();   // EVERY thread must reach this line, so the bounds check comes AFTER it

    if (x >= w || y >= h) return;
    int cx = threadIdx.x + 1, cy = threadIdx.y + 1;   // this thread's pixel inside the tile
    out[y * w + x] = sobel_value(tile[cy - 1][cx - 1], tile[cy - 1][cx], tile[cy - 1][cx + 1],
                                 tile[cy][cx - 1],                       tile[cy][cx + 1],
                                 tile[cy + 1][cx - 1], tile[cy + 1][cx], tile[cy + 1][cx + 1]);
}

// ------------------------------------------------------------------ Host side
static u8* d_in = nullptr;      // device (GPU) buffers, allocated once and reused
static u8* d_out = nullptr;
static size_t cap_in = 0, cap_out = 0;
static cudaEvent_t ev[4];       // GPU timestamps
static char dev_name[256] = "unknown";

void gpu_init() {
    CUDA_CHECK(cudaFree(0));    // forces the CUDA context to be created now, not inside a timed run
    for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventCreate(&ev[i]));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    snprintf(dev_name, sizeof dev_name, "%s", prop.name);
}

void gpu_cleanup() {
    cudaFree(d_in);
    cudaFree(d_out);
    for (int i = 0; i < 4; i++) cudaEventDestroy(ev[i]);
}

const char* gpu_name() { return dev_name; }

GpuTimes gpu_filter(Filter f, const u8* in, u8* out, int w, int h) {
    size_t in_bytes = (size_t)w * h * filter_in_channels(f);
    size_t out_bytes = (size_t)w * h;

    // Grow the device buffers only if this image is bigger than any seen before.
    if (in_bytes > cap_in)   { cudaFree(d_in);  CUDA_CHECK(cudaMalloc(&d_in, in_bytes));   cap_in = in_bytes; }
    if (out_bytes > cap_out) { cudaFree(d_out); CUDA_CHECK(cudaMalloc(&d_out, out_bytes)); cap_out = out_bytes; }

    dim3 block(TILE, TILE);
    dim3 grid((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);   // round up so the grid covers the image

    // Kernel launches are asynchronous, so a CPU timer would measure nothing useful.
    // CUDA events are timestamps recorded on the GPU itself, so they time the real work.
    CUDA_CHECK(cudaEventRecord(ev[0]));
    CUDA_CHECK(cudaMemcpy(d_in, in, in_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev[1]));

    switch (f) {
        case GRAY:         gray_kernel<<<grid, block>>>(d_in, d_out, w, h);          break;
        case BLUR:         blur_kernel<<<grid, block>>>(d_in, d_out, w, h);          break;
        case SOBEL:        sobel_kernel<<<grid, block>>>(d_in, d_out, w, h);         break;
        case SOBEL_SHARED: sobel_shared_kernel<<<grid, block>>>(d_in, d_out, w, h);  break;
    }
    CUDA_CHECK(cudaGetLastError());   // catches a bad launch immediately
    CUDA_CHECK(cudaEventRecord(ev[2]));

    CUDA_CHECK(cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev[3]));
    CUDA_CHECK(cudaEventSynchronize(ev[3]));

    float a, b, c;
    CUDA_CHECK(cudaEventElapsedTime(&a, ev[0], ev[1]));
    CUDA_CHECK(cudaEventElapsedTime(&b, ev[1], ev[2]));
    CUDA_CHECK(cudaEventElapsedTime(&c, ev[2], ev[3]));
    GpuTimes t;
    t.h2d = a; t.kernel = b; t.d2h = c;
    return t;
}
