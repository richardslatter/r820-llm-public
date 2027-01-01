#pragma once
// Reads GGUF v3 metadata and maps the tensor data.
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rx {

enum : uint32_t { GT_F32 = 0, GT_F16 = 1, GT_Q8_0 = 8, GT_Q6_K = 14, GT_BF16 = 30, GT_MXFP4 = 39, GT_MXFP8 = 43, GT_MXFP4_P = 354 };

struct Tensor {
    std::string name;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    const char * data = nullptr;
    template <class T> const T * as() const { return (const T *) data; }
};

class Gguf {
public:
    // first: path of the file, or of the first shard ("-00001-of-"): the others are opened too
    explicit Gguf(const std::string & first);
    ~Gguf();
    Gguf(const Gguf &) = delete;
    const Tensor & get(const std::string & name) const;       // throws if missing
    const Tensor & get(const std::string & name, uint32_t type, int64_t ne0, int64_t ne1, int64_t ne2 = 1) const; // and checks
    const Tensor * find(const std::string & name) const;
    double num(const std::string & key) const;                // scalar metadata, throws if missing
    bool has(const std::string & key) const { return kv_.count(key) > 0; }
    std::string str(const std::string & key) const;
    std::vector<double> nums(const std::string & key) const;
    std::vector<uint64_t> u64s(const std::string & key) const;
    std::vector<std::string_view> strs(const std::string & key) const;
    size_t file_bytes() const { size_t s = 0; for (auto & m : maps_) s += m.len; return s; }
private:
    struct Map {
        char * p = nullptr; size_t len = 0;
        Map() = default;
        Map(char * p_, size_t len_) : p(p_), len(len_) {}
        Map(Map && o) noexcept : p(o.p), len(o.len) { o.p = nullptr; o.len = 0; }
        Map & operator=(Map &&) = delete;
        Map(const Map &) = delete;
        ~Map();
    };
    struct Val { uint32_t type; uint32_t etype; uint64_t n; const char * p; const char * end; };
    void open(const std::string & path, bool meta);
    std::vector<Map> maps_;
    std::map<std::string, Val, std::less<>> kv_;
    std::map<std::string, Tensor, std::less<>> t_;
};

} // namespace rx
