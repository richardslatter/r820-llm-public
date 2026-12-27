#pragma once
// Picture files to pixels, as Pillow's convert("RGB") gives them, and its ImageOps.pad.
#include <cstdint>
#include <string_view>
#include <vector>

namespace rx {

struct Pixels {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb; // rows from the top, 3 bytes a pixel
    std::vector<uint8_t> a;   // alpha as convert("RGBA") gives it, a byte a pixel; empty if every pixel is opaque
};

Pixels image_decode(std::string_view file);       // PNG, JPEG, GIF (first frame), WebP, BMP; throws std::runtime_error
Pixels image_pad(const Pixels & p, int w, int h); // ImageOps.pad(image, (w, h), color=(127, 127, 127)): bicubic resize to fit, centred; no alpha

}
