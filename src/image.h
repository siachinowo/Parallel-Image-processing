// image.h - load / save images, make a test image, compare two outputs.
#pragma once
#include <string>
#include <vector>
#include "filters.h"

struct Image {
    int w = 0, h = 0;
    std::vector<u8> rgb;   // R,G,B,R,G,B,... row after row (always 3 bytes per pixel)
};

// Load PNG/JPG/BMP as RGB. Returns false (and prints why) on failure.
bool load_image(const std::string& path, Image& img);

// Save a 1-byte-per-pixel gray image as PNG.
bool save_gray_png(const std::string& path, const u8* gray, int w, int h);

// All .png/.jpg/.jpeg/.bmp files of a folder, sorted by name.
std::vector<std::string> list_images(const std::string& folder);

// A repeatable test picture (gradients + checkerboard + disc + noise) of any size.
// It has sharp AND soft edges, so Sobel and blur both have something to do.
Image make_synthetic(int size);

// Largest absolute difference between two buffers (0 = identical).
int max_diff(const u8* a, const u8* b, size_t n);
