// cpu_filters.cpp - sequential reference versions of every filter.
//
// All maths is INTEGER and the border rule is "clamp" (an out-of-image neighbour
// uses the nearest edge pixel). The GPU kernels use exactly the same formulas,
// so the GPU result must be IDENTICAL to this one (difference 0).
#include "filters.h"
#include <cstdlib>

static int clamp_int(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// gray = 0.299 R + 0.587 G + 0.114 B, written with integers (weights x1000, +500 to round)
static void gray_cpu(const u8* rgb, u8* out, int w, int h) {
    for (int i = 0; i < w * h; i++)
        out[i] = (u8)((299 * rgb[3 * i] + 587 * rgb[3 * i + 1] + 114 * rgb[3 * i + 2] + 500) / 1000);
}

// 3x3 Gaussian blur:  1 2 1 / 2 4 2 / 1 2 1, divided by 16 (+8 to round)
static void blur_cpu(const u8* in, u8* out, int w, int h) {
    const int k[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int sum = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                    sum += k[dy + 1][dx + 1] * in[clamp_int(y + dy, 0, h - 1) * w + clamp_int(x + dx, 0, w - 1)];
            out[y * w + x] = (u8)((sum + 8) / 16);
        }
}

// Sobel edge detection: edge = min(|Gx| + |Gy|, 255)
static void sobel_cpu(const u8* in, u8* out, int w, int h) {
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int xl = clamp_int(x - 1, 0, w - 1), xr = clamp_int(x + 1, 0, w - 1);   // left / right column
            int yu = clamp_int(y - 1, 0, h - 1), yd = clamp_int(y + 1, 0, h - 1);   // up / down row
            int tl = in[yu * w + xl], t = in[yu * w + x], tr = in[yu * w + xr];
            int l  = in[y  * w + xl],                     r  = in[y  * w + xr];
            int bl = in[yd * w + xl], b = in[yd * w + x], br = in[yd * w + xr];
            int gx = (tr + 2 * r + br) - (tl + 2 * l + bl);
            int gy = (bl + 2 * b + br) - (tl + 2 * t + tr);
            int m = abs(gx) + abs(gy);
            out[y * w + x] = (u8)(m > 255 ? 255 : m);
        }
}

void cpu_filter(Filter f, const u8* in, u8* out, int w, int h) {
    switch (f) {
        case GRAY:         gray_cpu(in, out, w, h);  break;
        case BLUR:         blur_cpu(in, out, w, h);  break;
        case SOBEL:
        case SOBEL_SHARED: sobel_cpu(in, out, w, h); break;   // same maths, different GPU kernel
    }
}
