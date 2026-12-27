#pragma once
// Q6_K rows -> the GPU's 4-row groups.
#include "gpu.h"
#include <cstring>

namespace rx {

// src: four rows of nb 210-byte blocks, `stride` bytes apart
inline void gq6_pack(const char * src, size_t stride, int nb, char * dst) {
    for (int b = 0; b < nb; ++b) for (int g = 0; g < 4; ++g) {
        const uint8_t * bl = (const uint8_t *) src + stride * (size_t) g + (size_t) b * 210;
        uint8_t w[256];
        for (int i = 0; i < 256; ++i) {
            const int h = i >> 7, k = i & 127, c = k >> 5, z = k & 31;
            const int lo = c < 2 ? bl[64 * h + 32 * c + z] & 15 : bl[64 * h + 32 * (c - 2) + z] >> 4;
            w[i] = (uint8_t) (lo | ((bl[128 + 32 * h + z] >> (2 * c)) & 3) << 4);
        }
        for (int k = 0; k < 8; ++k) {
            const int lane = 8 * g + k, sw = k >= 4; // lanes 4-7 swap halves, so a warp's activation loads hit all 32 banks
            const uint8_t * q1 = w + 32 * k + (sw ? 16 : 0), * q2 = w + 32 * k + (sw ? 0 : 16);
            uint8_t * ql = (uint8_t *) dst + b * 768 + lane * 16, * qh = (uint8_t *) dst + b * 768 + 512 + lane * 8;
            for (int m = 0; m < 16; ++m) ql[m] = (uint8_t) ((q1[m] & 15) | (q2[m] & 15) << 4);
            const auto hi = [&](const uint8_t * q, uint8_t * o) { for (int j = 0; j < 4; ++j) o[j] = (uint8_t) ((q[j] >> 4) << 4 | (q[4 + j] >> 4) << 6 | (q[8 + j] >> 4) << 2 | q[12 + j] >> 4); };
            hi(q1, qh); hi(q2, qh + 4);
            char * sc = dst + nb * 768 + b * 64 + lane * 2;
            sc[0] = (char) bl[192 + 2 * k + sw]; sc[1] = (char) bl[192 + 2 * k + 1 - sw];
        }
        memcpy(dst + nb * 832 + b * 8 + g * 2, bl + 208, 2);
    }
}

} // namespace rx
