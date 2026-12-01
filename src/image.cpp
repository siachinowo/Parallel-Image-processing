// image.cpp - image I/O using the stb single-header libraries (third_party/).
#define STB_IMAGE_IMPLEMENTATION          // these two lines must appear in exactly ONE .cpp file
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "image.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace fs = std::filesystem;

bool load_image(const std::string& path, Image& img) {
    int w, h, original_channels;
    u8* px = stbi_load(path.c_str(), &w, &h, &original_channels, 3);   // the 3 forces RGB
    if (!px) {
        fprintf(stderr, "cannot load '%s': %s\n", path.c_str(), stbi_failure_reason());
        return false;
    }
    img.w = w;
    img.h = h;
    img.rgb.assign(px, px + (size_t)w * h * 3);
    stbi_image_free(px);
    return true;
}

bool save_gray_png(const std::string& path, const u8* gray, int w, int h) {
    return stbi_write_png(path.c_str(), w, h, 1, gray, w) != 0;
}

std::vector<std::string> list_images(const std::string& folder) {
    std::vector<std::string> files;
    if (!fs::is_directory(folder)) return files;
    for (const auto& e : fs::directory_iterator(folder)) {
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
        if (e.is_regular_file() && (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp"))
            files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());   // same order on every run
    return files;
}

Image make_synthetic(int size) {
    Image img;
    img.w = img.h = size;
    img.rgb.resize((size_t)size * size * 3);
    unsigned seed = 12345;                                    // fixed seed => same picture every run
    const double cx = size / 2.0, cy = size / 2.0, radius = size / 4.0;
    for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++) {
            int r = 255 * x / size;                           // horizontal gradient
            int g = 255 * y / size;                           // vertical gradient
            int b = (((x / 32) + (y / 32)) & 1) ? 200 : 40;   // checkerboard -> sharp edges
            if (std::hypot(x - cx, y - cy) < radius) { r = 240; g = 240; b = 60; }   // bright disc
            seed = seed * 1664525u + 1013904223u;
            int noise = (int)((seed >> 24) % 16) - 8;         // small noise, -8..+7
            u8* p = &img.rgb[((size_t)y * size + x) * 3];
            p[0] = (u8)std::min(255, std::max(0, r + noise));
            p[1] = (u8)std::min(255, std::max(0, g + noise));
            p[2] = (u8)std::min(255, std::max(0, b + noise));
        }
    return img;
}

int max_diff(const u8* a, const u8* b, size_t n) {
    int worst = 0;
    for (size_t i = 0; i < n; i++) worst = std::max(worst, std::abs((int)a[i] - (int)b[i]));
    return worst;
}
