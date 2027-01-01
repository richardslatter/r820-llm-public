#pragma once
// Pictures: from a file to the patches the encoder reads, and what the card needs to turn them into rows of the language model.
#include "config.h"
#include "image.h"
#include "numa.h"
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace rx {

struct Picture {
    uint64_t id = 0;                    // of its file
    int vh = 0, vw = 0;                 // lines and columns of patches
    std::vector<uint8_t> rgb;           // [vh * 14][vw * 14][3]
    std::vector<uint16_t> rows;         // BF16 [tokens()][E]: start, lines of joined patches with a line end each, end. Empty until they are needed
    int tokens() const { return (vh + 2) / 3 * ((vw + 2) / 3 + 1) + 2; }
    int32_t token(int k) const;         // negative, and different for other pictures and places: how a conversation knows them again
};
struct PictureAt { int at; std::shared_ptr<Picture> p; }; // place of its first token in the prompt

void picture_grid(int w, int h, int & vh, int & vw);      // the patches of a picture of w x h pixels

class Pictures {                        // the last ones seen: a chat sends all of its pictures again with every turn
public:
    std::shared_ptr<Picture> get(std::string_view file); // throws
private:
    std::mutex mu_; std::vector<std::shared_ptr<Picture>> v_;
};

class Vision {                          // the encoder's weights
public:
    Vision(const std::string & gguf, Pool & pool);
    ~Vision();
    Vision(const Vision &) = delete;
    const char * weights() const { return w_; }            // pinned, P_VIS bytes
    void first_row(const Picture & p, int t, float * out) const; // patch t before the first layer: [V_W]
    static void turns(int n, float * out);                 // [n][cos 16, sin 16] of lines or columns 0 .. n-1
    void finish(Picture & p, const uint16_t * joined) const; // the card's rows [lines][columns][E] -> p.rows
private:
    char * w_ = nullptr;
    float * patch_ = nullptr; size_t patch_bytes_ = 0;     // 64-byte aligned [3 * 14 * 14][V_W]
    std::vector<float> bias_;                              // [V_W]
    std::vector<uint16_t> start_, line_, end_;
};

} // namespace rx
