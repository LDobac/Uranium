#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ur {

class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t n);
    std::array<uint8_t, 32> finish();

private:
    void block(const uint8_t* p);
    uint32_t h_[8];
    uint8_t buf_[64];
    size_t used_ = 0;
    uint64_t total_ = 0;
};

bool sha256_file(const std::string& path, std::array<uint8_t, 32>& out);

}
